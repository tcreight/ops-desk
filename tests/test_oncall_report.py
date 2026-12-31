"""`oncall` reporting each Investigation to its Desk, and what it says when it can't."""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import anyio
import httpx2
import pytest
from mcp.client.oauth import OAuthError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ops_desk.desk.auth import INVESTIGATIONS_WRITE, LAB_READ
from ops_desk.desk.database import Database
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli, desk_report
from ops_desk.oncall.desk_login import TOKEN_VARIABLE, desk_login
from ops_desk.oncall.desk_report import ReportOutcome, report_to_desk, report_url
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.records import Incident, Investigation, TimeToDiagnose, TokenUsage
from tests.fake_issuer import FakeIssuer
from tests.helpers import log_lines, running_desk, running_desk_with_auth
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel
from tests.serving import free_port, serving
from tests.test_oncall_claude import FAKE_KEY
from tests.test_oncall_cli import oncall, use_script
from tests.test_oncall_login import Browser, assert_no_secret_in, browser

__all__ = ["browser"]  # A fixture, used by name.

pytestmark = pytest.mark.anyio

BOTH = f"{LAB_READ} {INVESTIGATIONS_WRITE}"
MAYBE_STORED = "THE INVESTIGATION MAY NOT HAVE BEEN STORED: "


@pytest.fixture(autouse=True)
def quick_and_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setattr(desk_report, "RETRY_AFTER_SECONDS", (0.01, 0.01))


def failing_disk() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))


@pytest.fixture
async def desk(database: Database) -> AsyncIterator[tuple[str, FakeIssuer]]:
    store = InvestigationStore(database, "failing-disk")
    async with running_desk_with_auth(failing_disk(), store=store) as running:
        yield running


def stored(database: Database) -> list[tuple[str | None, str | None]]:
    with database.connect() as connection:
        return connection.execute(
            "SELECT diagnosis, failure FROM investigations ORDER BY reported_at"
        ).fetchall()


# --- The whole command -------------------------------------------------------------------


async def test_the_command_logs_in_investigates_and_stores_it(
    desk: tuple[str, FakeIssuer],
    database: Database,
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    captured = capsys.readouterr()
    assert "stored on the Desk as Investigation " in captured.err
    assert "The disk sda in pve-3 is failing." in captured.out
    ((diagnosis, failure),) = stored(database)
    assert diagnosis is not None
    assert failure is None
    # The scope came with the one login, without the person doing anything.
    (asked,) = issuer.authorize_requests
    assert {LAB_READ, INVESTIGATIONS_WRITE} <= set(asked["scope"].split())
    assert len(browser.opened) == 1
    assert_no_secret_in(captured.out + captured.err, issuer)


async def test_a_failed_investigation_is_stored_too_and_still_exits_1(
    desk: tuple[str, FakeIssuer],
    database: Database,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token(scope=BOTH))
    stop = InvestigationStoppedError("couldn't reach the model API")
    use_script(monkeypatch, ScriptedModel([SAMPLE_SCRIPT[0], stop]))
    assert await oncall("--desk", url) == 1
    assert "stored on the Desk as Investigation" in capsys.readouterr().err
    assert stored(database) == [(None, "couldn't reach the model API")]


async def test_a_login_from_before_there_was_storage_is_told_to_log_in_again(
    desk: tuple[str, FakeIssuer],
    database: Database,
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    # What that login has: AuthKit doesn't add a new default scope to it.
    claims = issuer.claims

    def without_the_new_scope(**changes: Any) -> dict[str, Any]:
        return claims(**{**changes, "scope": LAB_READ})

    monkeypatch.setattr(issuer, "claims", without_the_new_scope)
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == cli.EXIT_NOT_STORED == 3
    captured = capsys.readouterr()
    # The Finding is printed as ever.
    assert "The disk sda in pve-3 is failing." in captured.out
    assert "THE INVESTIGATION WAS NOT STORED" in captured.err
    assert INVESTIGATIONS_WRITE in captured.err
    assert "run oncall again with --new-login" in captured.err
    # It doesn't open the browser by itself: the person may have left.
    assert len(browser.opened) == 1
    assert stored(database) == []

    monkeypatch.setattr(issuer, "claims", claims)
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url, "--new-login") == 0
    assert len(stored(database)) == 1


async def test_an_environment_token_without_the_scope_names_the_variable(
    desk: tuple[str, FakeIssuer],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token())
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 3
    error = capsys.readouterr().err
    assert f"the token in {TOKEN_VARIABLE} doesn't have the scope {INVESTIGATIONS_WRITE}" in error
    assert "--new-login" not in error
    assert_no_secret_in(error, issuer)


@pytest.mark.parametrize("auth", [True, False])
async def test_a_desk_without_storage_is_not_an_error(
    auth: bool,
    browser: Browser,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    if auth:
        async with running_desk_with_auth(failing_disk()) as (url, _):
            assert await oncall("--desk", url, "--log-level", "info") == 0
    else:
        async with running_desk(failing_disk()) as url:
            assert await oncall("--desk", url, "--log-level", "info") == 0
    error = capsys.readouterr().err
    # Not in plain text: it is the usual case on a local Desk.
    assert "oncall:" not in error
    # The login does write a line of its own.
    lines = log_lines("\n".join(line for line in error.splitlines() if line.startswith("{")))
    assert [line["outcome"] for line in lines if line["event"] == "investigation reported"] == [
        "no_storage"
    ]
    # Nor is it an error in the Desk's own log.
    (refused,) = (line for line in lines if line.get("path") == "/investigations")
    assert (refused["status"], refused["level"]) == (501, "info")


async def test_a_database_that_is_down_keeps_the_finding_and_exits_3(
    browser: Browser, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = InvestigationStore(Database("postgresql://127.0.0.1:1/desk"), "failing-disk")
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    async with running_desk_with_auth(failing_disk(), store=store) as (url, _):
        assert await oncall("--desk", url) == 3
    captured = capsys.readouterr()
    assert "The disk sda in pve-3 is failing." in captured.out
    assert "the Desk answered 503: The Desk can't reach its storage" in captured.err


# --- The report by itself ---------------------------------------------------------------------


def failed_investigation() -> Investigation:
    return Investigation(
        incident=Incident.model_validate_json(
            '{"id": "INC-1", "summary": "s", "fired_at": "2026-12-01T01:30:00Z"}'
        ),
        model="m",
        max_tool_calls=2,
        tool_calls=(),
        failure="f",
        time_to_diagnose=TimeToDiagnose(
            tool_calls=0, tokens=TokenUsage(), cost_usd=None, wall_seconds=0
        ),
    )


async def report(url: str) -> ReportOutcome:
    """From another thread, because it starts its own event loop, as in the command."""
    login = desk_login(os.environ, url, may_ask=False)
    return await anyio.to_thread.run_sync(report_to_desk, failed_investigation(), url, login)


class Answers:
    """A Desk that gives these answers in turn, and keeps what it was sent."""

    def __init__(self, *statuses: int, headers: dict[str, str] | None = None) -> None:
        self._statuses = list(statuses)
        self._headers = headers
        self.bodies: list[bytes] = []
        self.paths: list[str] = []

    async def handle(self, request: Request) -> Response:
        self.bodies.append(await request.body())
        self.paths.append(request.url.path)
        return JSONResponse(
            {"id": "an-id", "detail": "why"}, self._statuses.pop(0), headers=self._headers
        )

    @asynccontextmanager
    async def serve(self) -> AsyncGenerator[str]:
        port = free_port()
        route = Route("/{path:path}", self.handle, methods=["GET", "POST"])
        async with serving(Starlette(routes=[route]), port):
            yield f"http://127.0.0.1:{port}/mcp"


async def test_a_desk_that_recovers_gets_the_very_same_report_again() -> None:
    desk = Answers(503, 502, 201)
    async with desk.serve() as url:
        outcome = await report(url)
    assert outcome == ReportOutcome("stored", "stored on the Desk as Investigation an-id")
    assert len(desk.bodies) == 3
    # The same bytes, so the same report_id, which is what the Desk goes by.
    assert len(set(desk.bodies)) == 1


@pytest.mark.parametrize(
    ("status", "attempts"), [(503, 3), (500, 1), (422, 1), (409, 1), (413, 1), (403, 1)]
)
async def test_a_refusal_is_tried_again_only_if_that_can_help(status: int, attempts: int) -> None:
    desk = Answers(*[status] * attempts)
    async with desk.serve() as url:
        outcome = await report(url)
    assert outcome.status == "failed"
    assert outcome.message.startswith("THE INVESTIGATION WAS NOT STORED: ")
    assert f"the Desk answered {status}" in outcome.message
    assert len(desk.bodies) == attempts


@pytest.mark.parametrize("first", ["no answer", 502, 504])
@pytest.mark.parametrize("then", [503, 500, 403, "login"])
async def test_once_an_answer_was_lost_nobody_knows_whether_it_was_stored(
    first: int | str, then: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first attempt may have been stored. A proxy's 502 or 504 says as little.
    post = httpx2.AsyncClient.post
    attempts: list[int] = []

    async def lossy(self: httpx2.AsyncClient, *args: Any, **kwargs: Any) -> httpx2.Response:
        attempts.append(1)
        if len(attempts) == 1 and first == "no answer":
            raise httpx2.ReadError("connection reset")
        if len(attempts) > 1 and then == "login":
            raise OAuthError("the token ran out")
        return await post(self, *args, **kwargs)

    monkeypatch.setattr(httpx2.AsyncClient, "post", lossy)
    statuses = [first] if isinstance(first, int) else []
    statuses += [then] * 2 if isinstance(then, int) else []
    async with Answers(*statuses).serve() as url:
        outcome = await report(url)
    assert outcome.status == "failed"
    assert outcome.message.startswith(MAYBE_STORED)


@pytest.mark.parametrize("status", [404, 405])
async def test_a_desk_from_before_there_was_storage_is_not_an_error(status: int) -> None:
    async with Answers(status).serve() as url:
        outcome = await report(url)
    assert outcome.status == "no_storage"


async def test_a_redirect_is_not_followed() -> None:
    # It would take the record, and maybe the token, somewhere else.
    elsewhere = Answers(201)
    async with (
        elsewhere.serve() as other,
        Answers(307, headers={"Location": other}).serve() as url,
    ):
        assert (await report(url)).status == "failed"
    assert elsewhere.bodies == []


async def test_a_desk_that_is_gone_is_a_message_and_not_a_crash() -> None:
    outcome = await report(f"http://127.0.0.1:{free_port()}/mcp")
    assert outcome.status == "failed"
    assert "can't reach the Desk at" in outcome.message
    # A connection can also break after the Desk has stored the report.
    assert outcome.message.startswith(MAYBE_STORED)


@pytest.mark.parametrize("answers", [True, False])
async def test_a_wait_is_announced_and_has_an_end(
    answers: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(desk_report, "SAY_SO_AFTER_SECONDS", 0.2)
    monkeypatch.setattr(desk_report, "TOTAL_TIMEOUT_SECONDS", 20 if answers else 0.6)
    done = anyio.Event()

    async def slow(_: Request) -> Response:
        with anyio.move_on_after(0.5 if answers else 10):
            await done.wait()
        return JSONResponse({"id": "an-id"}, 201)

    said: list[str] = []
    port = free_port()
    async with serving(Starlette(routes=[Route("/{_:path}", slow, methods=["POST"])]), port):
        url = f"http://127.0.0.1:{port}/mcp"
        login = desk_login(os.environ, url, may_ask=False)
        outcome = await anyio.to_thread.run_sync(
            report_to_desk, failed_investigation(), url, login, lambda: said.append("waiting")
        )
        done.set()
    assert said == ["waiting"]
    assert outcome.status == ("stored" if answers else "failed")
    assert answers or "no answer from the Desk" in outcome.message
    # The Desk may have stored it and been too slow to say so.
    assert answers or outcome.message.startswith(MAYBE_STORED)


async def test_a_quick_answer_is_not_announced() -> None:
    said: list[str] = []
    async with Answers(201).serve() as url:
        login = desk_login(os.environ, url, may_ask=False)
        await anyio.to_thread.run_sync(
            report_to_desk, failed_investigation(), url, login, lambda: said.append("waiting")
        )
        await anyio.sleep(0.05)
    assert said == []


def test_ctrl_c_while_reporting_does_not_lose_the_message(monkeypatch: pytest.MonkeyPatch) -> None:
    async def interrupted(*_: object) -> ReportOutcome:
        raise KeyboardInterrupt

    monkeypatch.setattr(desk_report, "_report", interrupted)
    url = "http://127.0.0.1:1/mcp"
    outcome = report_to_desk(
        failed_investigation(), url, desk_login(os.environ, url, may_ask=False)
    )
    assert outcome.status == "failed"
    assert "interrupted" in outcome.message
    assert outcome.message.startswith(MAYBE_STORED)


@pytest.mark.parametrize(
    ("desk_url", "expected"),
    [
        ("http://127.0.0.1:8000/mcp", "http://127.0.0.1:8000/investigations"),
        ("https://desk.example/mcp/", "https://desk.example/investigations"),
        ("https://desk.example/lab/mcp?x=1", "https://desk.example/lab/investigations"),
    ],
)
def test_the_report_goes_next_to_the_mcp_endpoint(desk_url: str, expected: str) -> None:
    assert report_url(desk_url) == httpx2.URL(expected)


async def test_a_lost_answer_is_not_a_second_investigation(
    desk: tuple[str, FakeIssuer], database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Desk stores it, and the connection breaks before the agent hears so.
    url, issuer = desk
    monkeypatch.setenv(TOKEN_VARIABLE, issuer.token(scope=BOTH))
    send = httpx2.AsyncClient.post
    attempts = threading.Semaphore(1)

    async def loses_the_first_answer(
        self: httpx2.AsyncClient, *args: object, **options: object
    ) -> httpx2.Response:
        response = await send(self, *args, **options)  # type: ignore[arg-type]
        if attempts.acquire(blocking=False):
            raise httpx2.ReadError("connection reset")
        return response

    monkeypatch.setattr(httpx2.AsyncClient, "post", loses_the_first_answer)
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    assert len(stored(database)) == 1
