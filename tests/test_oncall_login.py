"""The On-call agent logging in to a Desk with auth on, against a local fake AuthKit."""

from __future__ import annotations

import os
import stat
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import anyio
import httpx2
import pytest
from mcp.server.auth.provider import AccessToken
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from ops_desk import logs
from ops_desk.desk.access_tokens import AnswerRefusals, AuthKitTokenVerifier, RefusedError
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli
from ops_desk.oncall.desk_login import TOKEN_VARIABLE, desk_login, login_directory
from ops_desk.oncall.model import ModelTurn, ToolReply
from tests.fake_issuer import FakeIssuer
from tests.helpers import leaked_parts, running_desk_with_auth
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel
from tests.serving import free_port, serving
from tests.test_oncall_claude import FAKE_KEY
from tests.test_oncall_cli import oncall, use_script

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)


@pytest.fixture
async def desk() -> AsyncIterator[tuple[str, FakeIssuer]]:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk_with_auth(lab) as running:
        yield running


class Browser:
    """Stands in for the person's browser, already logged in to AuthKit."""

    def __init__(self) -> None:
        self.opened: list[str] = []
        self.before_consent: Callable[[str], None] = lambda _: None

    def open(self, url: str) -> bool:
        self.opened.append(url)
        # The agent waits for this in its event loop, so do it elsewhere.
        threading.Thread(target=self._visit, args=(url,), daemon=True).start()
        return True

    def _visit(self, url: str) -> None:
        with httpx2.Client(timeout=10) as client:
            authorize_url = client.get(url).headers["Location"]
            self.before_consent(authorize_url)
            client.get(authorize_url, follow_redirects=True)


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> Browser:
    """A browser, and a person at the terminal who may be asked to use it."""
    browser = Browser()
    monkeypatch.setattr("webbrowser.open", browser.open)
    monkeypatch.setattr(cli, "_at_a_terminal", lambda: True)
    return browser


def assert_no_secret_in(text: str, issuer: FakeIssuer) -> None:
    assert issuer.secrets
    for secret in issuer.secrets:
        assert secret not in text


# --- Logging in with the browser --------------------------------------------------------


async def test_the_agent_logs_in_and_completes_an_investigation(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url, "--incident", "INC-1") == 0
    captured = capsys.readouterr()
    assert "The disk sda in pve-3 is failing." in captured.out
    assert_no_secret_in(captured.out + captured.err, issuer)

    # It registered itself, as a client that can't keep a secret.
    (registration,) = issuer.registrations
    assert registration["token_endpoint_auth_method"] == "none"
    (asked,) = issuer.authorize_requests
    assert asked["code_challenge_method"] == "S256"
    assert asked["resource"] == url
    assert "lab:read" in asked["scope"].split()
    assert "investigations:write" not in asked["scope"]
    assert urlsplit(asked["redirect_uri"]).hostname == "127.0.0.1"
    assert len(asked["state"]) >= 32


async def test_the_login_is_kept_for_the_next_run_where_only_this_user_can_read_it(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    url, _ = desk
    directory = tmp_path / "state" / "ops-desk"
    # As if something else had made it, open to everyone.
    directory.mkdir(parents=True)
    directory.chmod(0o755)
    # SQLite takes an empty file for a new database.
    (directory / "oauth.sqlite3").touch()
    (directory / "oauth.sqlite3").chmod(0o644)
    for _ in range(2):
        use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
        assert await oncall("--desk", url) == 0
    assert len(browser.opened) == 1
    if sys.platform != "win32":
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        (file,) = directory.iterdir()
        assert stat.S_IMODE(file.stat().st_mode) == 0o600


async def test_a_callback_with_the_wrong_state_is_ignored(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another page on this machine sends the agent a code of its own.
    url, issuer = desk
    forged: list[int] = []

    def forge(authorize_url: str) -> None:
        redirect_uri = dict(parse_qsl(urlsplit(authorize_url).query))["redirect_uri"]
        answer = httpx2.get(redirect_uri, params={"code": "forged", "state": "guess"})
        forged.append(answer.status_code)

    browser.before_consent = forge
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    assert forged == [404]
    assert "forged" not in [request.get("code") for request in issuer.token_requests]


async def test_an_account_authkit_does_not_know_cannot_log_in(
    desk: tuple[str, FakeIssuer], browser: Browser, capsys: pytest.CaptureFixture[str]
) -> None:
    url, issuer = desk
    issuer.user = None
    assert await oncall("--desk", url) == 2
    error = capsys.readouterr().err
    assert f"can't log in to the Desk at {url}" in error
    assert "Traceback" not in error


async def test_an_account_that_is_not_allowlisted_is_told_so(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # AuthKit lets it in, as if sign-up had been left open. The Desk doesn't.
    url, issuer = desk
    issuer.user = "user_stranger"
    assert await oncall("--desk", url) == 2
    error = capsys.readouterr().err
    assert "user_stranger is not on this Desk's allowlist" in error
    # The Desk was reached, so don't say otherwise.
    assert f"the Desk at {url} refused this login" in error
    assert "can't reach" not in error
    assert "--new-login" in error
    assert str(tmp_path / "state" / "ops-desk") in error
    assert_no_secret_in(error, issuer)


async def test_a_new_login_replaces_a_refused_one(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, issuer = desk
    issuer.user = "user_stranger"
    assert await oncall("--desk", url) == 2
    # Now another account is logged in to AuthKit. The kept login is still the
    # old one, and only the person can know that it's the wrong one.
    issuer.user = "user_allowed"
    assert await oncall("--desk", url) == 2
    assert len(browser.opened) == 1

    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url, "--new-login") == 0
    assert len(browser.opened) == 2
    # And that one is kept.
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    assert len(browser.opened) == 2


async def test_a_new_login_leaves_other_desks_alone(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, _ = desk
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk_with_auth(lab) as (other_url, _):
        for arguments in (["--desk", url], ["--desk", other_url, "--new-login"], ["--desk", url]):
            use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
            assert await oncall(*arguments) == 0
    assert len(browser.opened) == 2


@pytest.mark.parametrize("why", ["nobody at the terminal", "a token in the environment"])
async def test_a_new_login_that_cannot_happen_forgets_nothing(
    why: str,
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    with monkeypatch.context() as patch:
        if why == "nobody at the terminal":
            patch.setattr(cli, "_at_a_terminal", lambda: False)
        else:
            patch.setenv(TOKEN_VARIABLE, issuer.token())
        assert await oncall("--desk", url, "--new-login") == 2
    assert "--new-login" in capsys.readouterr().err
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    assert len(browser.opened) == 1


@pytest.mark.parametrize("arguments", [[], ["--new-login"]])
async def test_logins_that_cannot_be_read_name_the_directory(
    arguments: list[str],
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    directory = tmp_path / "state" / "ops-desk"
    directory.mkdir(parents=True)
    (directory / "oauth.sqlite3").write_bytes(b"not a database" * 500)
    assert await oncall("--desk", desk[0], *arguments) == 2
    error = capsys.readouterr().err
    assert f"the logins kept in {directory} can't be used" in error
    assert "delete that directory" in error


async def test_a_desk_that_cannot_check_tokens_was_still_reached(
    desk: tuple[str, FakeIssuer], browser: Browser, capsys: pytest.CaptureFixture[str]
) -> None:
    url, issuer = desk
    issuer.jwks_status = 500
    assert await oncall("--desk", url) == 2
    error = capsys.readouterr().err
    assert f"the Desk at {url} refused: The Desk can't check tokens" in error
    # Another login wouldn't help.
    assert "--new-login" not in error


async def test_a_refused_environment_token_says_where_it_came_from(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token(sub="user_stranger"))
    assert await oncall("--desk", url) == 2
    error = capsys.readouterr().err
    assert f"allowlist. The token came from {TOKEN_VARIABLE}." in error
    assert "--new-login" not in error


@pytest.mark.parametrize("broken", ["registration", "default scope"])
async def test_an_authkit_that_is_not_set_up_is_an_error_not_a_hang(
    broken: str,
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    if broken == "registration":
        issuer.registration_open = False
        expected = "does not allow Dynamic Client Registration"
    else:
        issuer.default_scopes = []
        expected = "invalid_scope"
    assert await oncall("--desk", url) == 2
    assert expected in capsys.readouterr().err


async def test_with_nobody_at_the_terminal_no_browser_opens(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_at_a_terminal", lambda: False)
    url, _ = desk
    assert await oncall("--desk", url) == 2
    assert browser.opened == []


# --- A token from the environment ----------------------------------------------------------


async def test_a_token_from_the_environment_needs_no_browser(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    url, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, f"{issuer.token()}\n")
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    captured = capsys.readouterr()
    assert_no_secret_in(captured.out + captured.err, issuer)
    # Whoever set it looks after it, so the agent keeps no copy.
    assert not (tmp_path / "state").exists()


async def test_a_token_is_never_sent_to_a_desk_it_was_not_issued_for(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, issuer = desk
    received: list[str | None] = []

    async def record(request: Request) -> Response:
        received.append(request.headers.get("Authorization"))
        return Response(status_code=500)

    port = free_port()
    elsewhere = Starlette(routes=[Route("/mcp", record, methods=["GET", "POST"])])
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token())
    async with serving(elsewhere, port):
        assert await oncall("--desk", f"http://127.0.0.1:{port}/mcp") == 2
    assert received == []
    error = capsys.readouterr().err
    assert f"{TOKEN_VARIABLE} was not issued for the Desk at" in error
    assert_no_secret_in(error, issuer)


async def test_a_stored_login_is_not_used_for_another_desk(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, _ = desk
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    received: list[str | None] = []

    async def record(request: Request) -> Response:
        received.append(request.headers.get("Authorization"))
        return Response(status_code=500)

    port = free_port()
    elsewhere = Starlette(routes=[Route("/mcp", record, methods=["GET", "POST"])])
    async with serving(elsewhere, port):
        assert await oncall("--desk", f"http://127.0.0.1:{port}/mcp") == 2
    assert received
    assert set(received) == {None}


async def test_a_token_is_not_sent_over_plain_http(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token(aud="http://desk.example/mcp"))
    assert await oncall("--desk", "http://desk.example/mcp") == 2
    assert "Refusing to send credentials to http://desk.example" in capsys.readouterr().err


@pytest.mark.parametrize("token", ["my-secret", "my.secret.token", "my-sécret"])
async def test_something_that_is_no_token_is_refused_without_repeating_it(
    token: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(TOKEN_VARIABLE, token)
    assert await oncall() == 2
    error = capsys.readouterr().err
    assert error == f"oncall: {TOKEN_VARIABLE} is not an access token\n"


async def test_the_record_and_the_login_never_show_a_token(
    desk: tuple[str, FakeIssuer],
) -> None:
    url, issuer = desk
    login = desk_login({TOKEN_VARIABLE: issuer.token()}, url, may_ask=False)
    investigation = await cli.investigate_on_desk(
        cli.parse_args(["--desk", url]), ScriptedModel(SAMPLE_SCRIPT), login
    )
    shown = f"{investigation.model_dump_json()} {investigation!r} {login!r} {login.auth!r}"
    assert_no_secret_in(shown, issuer)


# --- A token that runs out part way ------------------------------------------------------------


class BeforeSecondTurn(ScriptedModel):
    """Does something once the first tool calls are done."""

    happens: Callable[[], None]

    async def send(
        self,
        *,
        tool_replies: Sequence[ToolReply] = (),
        text: str | None = None,
        may_call_tools: bool = True,
    ) -> ModelTurn:
        if len(self.sent) == 1:
            self.happens()
        return await super().send(
            tool_replies=tool_replies, text=text, may_call_tools=may_call_tools
        )


async def test_a_token_that_runs_out_is_renewed_without_asking(
    desk: tuple[str, FakeIssuer], browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, issuer = desk
    issuer.token_seconds = 1
    model = BeforeSecondTurn(SAMPLE_SCRIPT)
    model.happens = lambda: time.sleep(1.1)
    use_script(monkeypatch, model)
    assert await oncall("--desk", url) == 0
    assert "refresh_token" in [request["grant_type"] for request in issuer.token_requests]
    assert len(browser.opened) == 1


def assert_record_was_kept(captured: str, reason: str) -> None:
    assert f"No Finding: the login to the Desk at {reason}" in captured
    # get_incident, the first turn's three calls and the one that failed.
    assert "Tool calls:    5" in captured
    assert "Cost:          $0.0292" in captured


async def test_logging_in_and_renewing_put_no_code_or_token_in_the_logs(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Without the safety net, which knows what an access token looks like.
    monkeypatch.setattr(logs, "_mask", lambda line: line)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    url, issuer = desk
    issuer.token_seconds = 1
    model = BeforeSecondTurn(SAMPLE_SCRIPT)
    model.happens = lambda: time.sleep(1.1)
    use_script(monkeypatch, model)
    assert await oncall("--desk", url, "--log-level", "debug") == 0
    error = capsys.readouterr().err
    # The SDK's own lines about the login are there.
    assert '"logger": "mcp.client.oauth"' in error
    # The code, and two of each kind of token.
    assert len(issuer.secrets) == 5
    for secret in issuer.secrets:
        assert leaked_parts(error, secret) == []


async def test_a_login_that_cannot_be_renewed_keeps_the_record(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    issuer.token_seconds = 1

    def revoke() -> None:
        issuer.revoke_refresh_tokens()
        time.sleep(1.1)

    model = BeforeSecondTurn(SAMPLE_SCRIPT)
    model.happens = revoke
    use_script(monkeypatch, model)
    assert await oncall("--desk", url) == 1
    captured = capsys.readouterr()
    assert_record_was_kept(captured.out, url)
    assert_no_secret_in(captured.out + captured.err, issuer)
    # Its clock is running, and nobody may be there: it doesn't ask again.
    assert len(browser.opened) == 1


async def test_an_environment_token_that_runs_out_keeps_the_record(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk

    async def expired(self: AuthKitTokenVerifier, token: str) -> None:
        return None

    model = BeforeSecondTurn(SAMPLE_SCRIPT)
    model.happens = lambda: monkeypatch.setattr(AuthKitTokenVerifier, "verify_token", expired)
    use_script(monkeypatch, model)
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token())
    assert await oncall("--desk", url) == 1
    captured = capsys.readouterr()
    assert_record_was_kept(captured.out, url)
    assert_no_secret_in(captured.out + captured.err, issuer)


@pytest.mark.parametrize("refusal", ["not allowed", "no scope", "keys", "a proxy"])
async def test_a_desk_that_starts_refusing_ends_the_investigation(
    refusal: str,
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Going on would mean a Finding on partial evidence.
    url, issuer = desk

    async def refuse(self: AuthKitTokenVerifier, token: str) -> AccessToken:
        if refusal == "not allowed":
            raise RefusedError(403, "user_allowed is not on this Desk's allowlist.")
        if refusal == "keys":
            raise RefusedError(503, "The Desk can't check tokens at the moment.")
        return AccessToken(token="", client_id="client_test", scopes=[], resource=url)

    async def bad_gateway(
        self: AuthKitTokenVerifier, scope: Scope, receive: Receive, send: Send
    ) -> None:
        await Response("<h1>Bad gateway</h1>", status_code=502)(scope, receive, send)

    def start_refusing() -> None:
        if refusal == "a proxy":
            monkeypatch.setattr(AnswerRefusals, "__call__", bad_gateway)
        else:
            monkeypatch.setattr(AuthKitTokenVerifier, "verify_token", refuse)

    model = BeforeSecondTurn(SAMPLE_SCRIPT)
    model.happens = start_refusing
    use_script(monkeypatch, model)
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token())
    assert await oncall("--desk", url) == 1
    output = capsys.readouterr().out
    assert "No Finding: the " in output
    assert f"the Desk at {url}" in output
    # get_incident, the first turn's three calls and the one that was refused.
    assert "Tool calls:    5" in output


# --- Where logins are kept ----------------------------------------------------------------


def test_a_relative_state_directory_is_ignored() -> None:
    # It would put logins in whatever repo the agent is run from.
    default = Path.home() / ".local" / "state" / "ops-desk"
    assert login_directory({"XDG_STATE_HOME": "state"}) == default
    assert login_directory({}) == default


def test_no_test_can_reach_the_real_home() -> None:
    pwd = pytest.importorskip("pwd")
    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert Path.home() != real_home
    assert not login_directory({}).is_relative_to(real_home / ".local")


def prepared_store(directory: Path, *files: str) -> None:
    directory.mkdir(parents=True)
    for name in files:
        (directory / name).touch()
        (directory / name).chmod(0o644)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_a_link_in_the_login_directory_leaves_its_target_alone(tmp_path: Path) -> None:
    prepared_store(tmp_path / "elsewhere", "shared")
    target = tmp_path / "elsewhere" / "shared"
    directory = tmp_path / "state" / "ops-desk"
    prepared_store(directory)
    (directory / "link").symlink_to(target)
    desk_login(
        {"XDG_STATE_HOME": str(tmp_path / "state")}, "https://desk.example/mcp", may_ask=True
    )
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_one_file_that_cannot_be_closed_off_does_not_lose_the_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "state" / "ops-desk"
    prepared_store(directory, "a", "stubborn", "z")
    chmod = Path.chmod

    def refuse_one(path: Path, mode: int) -> None:
        if path.name == "stubborn":
            raise PermissionError(1, "Operation not permitted")
        chmod(path, mode)

    monkeypatch.setattr(Path, "chmod", refuse_one)
    login = desk_login(
        {"XDG_STATE_HOME": str(tmp_path / "state")}, "https://desk.example/mcp", may_ask=True
    )
    # It says where the login is kept only if it is kept.
    assert str(directory) in login.after_refusal()
    # The files after it were still seen to, and nobody else can reach any of them.
    modes = {file.name: stat.S_IMODE(file.stat().st_mode) for file in directory.iterdir()}
    assert modes == {"a": 0o600, "stubborn": 0o644, "z": 0o600}
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700


async def test_without_a_place_to_keep_it_the_login_lasts_one_run(
    desk: tuple[str, FakeIssuer],
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "file"))
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    with anyio.fail_after(30):
        assert await oncall("--desk", desk[0]) == 0
