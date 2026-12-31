"""`uv run desk`: the one command that runs the Desk locally."""

from __future__ import annotations

import logging
import os
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from ops_desk.desk import __main__ as desk_main
from ops_desk.desk.__main__ import main, parse_args
from ops_desk.desk.auth import AuthSettings
from ops_desk.desk.slow_readers import DropsSlowReaders
from ops_desk.lab.scenario import SCENARIOS, packaged_scenarios
from ops_desk.lab.simulated import SimulatedLab


def test_desk_is_an_installed_command() -> None:
    (script,) = entry_points(group="console_scripts", name="desk")
    assert script.value == "ops_desk.desk.__main__:main"


@pytest.fixture(autouse=True)
def no_desk_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own DESK_ settings out of these tests."""
    for name in [name for name in os.environ if name.startswith("DESK_")]:
        monkeypatch.delenv(name)


def test_defaults_to_localhost_8000() -> None:
    # Localhost only by default: a local Desk should never listen on the LAN
    # unless asked to.
    args = parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8000)


def test_host_and_port_can_be_chosen() -> None:
    args = parse_args(["--host", "0.0.0.0", "--port", "9000", "--auth", "off"])
    assert (args.host, args.port) == ("0.0.0.0", 9000)


def test_serves_the_packaged_base_scenario_by_default() -> None:
    assert parse_args([]).scenario is None


def test_a_scenario_file_can_be_chosen() -> None:
    assert parse_args(["--scenario", "lab.yaml"]).scenario == Path("lab.yaml")


@pytest.mark.parametrize("name", packaged_scenarios())
def test_a_packaged_scenario_can_be_chosen_by_name(name: str) -> None:
    # In a container there is no path to the packaged files worth knowing.
    assert parse_args(["--scenario", name]).scenario == SCENARIOS / f"{name}.yaml"


def test_a_file_is_never_mistaken_for_a_packaged_name() -> None:
    assert parse_args(["--scenario", "./base"]).scenario == Path("base")
    assert parse_args(["--scenario", "base.yaml"]).scenario == Path("base.yaml")


def test_an_unknown_scenario_name_lists_the_packaged_ones(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        parse_args(["--scenario", "no-such"])
    assert raised.value.code == 2
    error = capsys.readouterr().err
    assert "no packaged Scenario named 'no-such'" in error
    assert ", ".join(packaged_scenarios()) in error


def test_the_environment_configures_the_desk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESK_SCENARIO", "failing-disk")
    monkeypatch.setenv("DESK_ALLOWED_HOSTS", "desk.example, rack.example:8000,")
    monkeypatch.setenv("DESK_AUTH", "off")
    args = parse_args([])
    assert args.scenario == SCENARIOS / "failing-disk.yaml"
    assert args.allowed_hosts == ("desk.example", "rack.example:8000")


def test_a_flag_beats_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESK_SCENARIO", "failing-disk")
    monkeypatch.setenv("DESK_ALLOWED_HOSTS", "desk.example")
    monkeypatch.setenv("DESK_AUTH", "off")
    args = parse_args(["--scenario", "base", "--allowed-hosts", "other.example"])
    assert args.scenario == SCENARIOS / "base.yaml"
    assert args.allowed_hosts == ("other.example",)


def test_an_empty_environment_variable_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESK_SCENARIO", "")
    monkeypatch.setenv("DESK_ALLOWED_HOSTS", "")
    args = parse_args([])
    assert args.scenario is None
    assert args.allowed_hosts == ()


@pytest.mark.parametrize("value", ["https://desk.example", "desk.example/mcp", "*", "*.example"])
def test_an_allowed_host_that_could_never_match_is_refused(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Otherwise it starts fine and then answers 421 to everyone.
    with pytest.raises(SystemExit):
        parse_args(["--allowed-hosts", value])
    assert "is not a hostname" in capsys.readouterr().err


def test_a_bad_scenario_stops_the_desk_before_it_serves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\n")
    with pytest.raises(SystemExit) as raised:
        main(["--scenario", str(bad)])
    assert raised.value.code == 2
    assert "seed: Field required" in capsys.readouterr().err


def test_the_desk_serves_the_scenario_it_was_started_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = tmp_path / "chosen.yaml"
    chosen.write_text("name: chosen\nseed: 4\nlab_clock: 2026-12-01T03:00:00Z\n")
    served: list[SimulatedLab] = []

    def fake_create_app(lab: SimulatedLab, **options: object) -> str:
        served.append(lab)
        return "app"

    # Stand in for the web app and the server: this test is about which lab
    # main() hands to the Desk, not about serving it.
    def fake_run(app: object, **options: object) -> None:
        # Without this one, slow readers could fill the machine's memory.
        assert options["http"] is DropsSlowReaders

    monkeypatch.setattr(desk_main, "create_app", fake_create_app)
    monkeypatch.setattr(desk_main.uvicorn, "run", fake_run)
    main(["--scenario", str(chosen)])
    (lab,) = served
    assert lab.scenario.name == "chosen"


def test_the_log_level_can_be_chosen(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert parse_args([]).log_level == logging.INFO
    monkeypatch.setenv("DESK_LOG_LEVEL", "error")
    assert parse_args([]).log_level == logging.ERROR
    assert parse_args(["--log-level", "debug"]).log_level == logging.DEBUG
    monkeypatch.setenv("DESK_LOG_LEVEL", "loud")
    with pytest.raises(SystemExit):
        parse_args([])
    assert "must be one of: debug, info, warning, error" in capsys.readouterr().err


# --- Auth: on, off on purpose, or not started ------------------------------------------

AUTHKIT = {
    "DESK_AUTH_ISSUER": "https://auth.example",
    "DESK_PUBLIC_URL": "https://desk.example",
    "DESK_ALLOWED_USERS": "user_1, user_2",
}
IN_THE_CONTAINER = ["--host", "0.0.0.0"]


def refusal(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as raised:
        parse_args(argv)
    assert raised.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_a_local_desk_needs_no_auth_settings(host: str) -> None:
    assert parse_args(["--host", host]).auth is None


@pytest.mark.parametrize(
    "argv",
    [
        IN_THE_CONTAINER,
        ["--host", "::"],
        ["--host", "198.51.100.11"],
        ["--host", "desk.example"],
        # Local, but reached by a public name: behind a tunnel or a proxy.
        ["--allowed-hosts", "desk.example"],
    ],
)
def test_a_desk_others_can_reach_does_not_start_without_auth(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert "refusing to serve other machines without auth" in refusal(capsys, *argv)
    # Only saying so on purpose opens it.
    assert parse_args([*argv, "--auth", "off"]).auth is None


def test_the_environment_turns_auth_on(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in AUTHKIT.items():
        monkeypatch.setenv(name, value)
    args = parse_args(IN_THE_CONTAINER)
    assert args.auth == AuthSettings(
        issuer="https://auth.example",
        public_url="https://desk.example",
        allowed_users=frozenset({"user_1", "user_2"}),
    )
    # The public name is accepted without setting it a second time.
    assert args.allowed_hosts == ("desk.example",)


@pytest.mark.parametrize("missing", AUTHKIT)
@pytest.mark.parametrize("argv", [IN_THE_CONTAINER, []])
def test_partly_configured_auth_does_not_start(
    missing: str,
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, value in AUTHKIT.items():
        monkeypatch.setenv(name, "" if name == missing else value)
    # Not even on this machine alone, where auth is optional.
    assert f"also set {missing}" in refusal(capsys, *argv)


def test_required_without_settings_does_not_start(capsys: pytest.CaptureFixture[str]) -> None:
    assert f"also set {', '.join(AUTHKIT)}" in refusal(capsys, "--auth", "required")


@pytest.mark.parametrize("name", ["DESK_AUTH_ISSUER", "DESK_ALLOWED_USERS"])
def test_off_together_with_auth_settings_is_a_contradiction(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(name, AUTHKIT[name])
    assert "unset one or the other" in refusal(capsys, "--auth", "off")


def test_a_misspelt_auth_mode_does_not_start(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DESK_AUTH", "false")
    refusal(capsys)


@pytest.mark.parametrize("name", ["DESK_AUTH_ISSUER", "DESK_PUBLIC_URL"])
@pytest.mark.parametrize(
    "url",
    [
        "http://auth.example",
        "auth.example",
        "https://auth.example/mcp",
        "https://auth.example?x=1",
        "https://me@auth.example",
        "https://auth.example:port",
        "https://[auth.example",
    ],
)
def test_a_url_tokens_could_not_safely_be_checked_against_is_refused(
    name: str, url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for setting, value in (AUTHKIT | {name: url}).items():
        monkeypatch.setenv(setting, value)
    assert f"error: {name} must" in refusal(capsys)


@pytest.mark.parametrize("url", ["https://Desk.example/", "https://desk.example:443"])
def test_the_public_url_is_tidied_because_tokens_are_compared_with_it(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for setting, value in (AUTHKIT | {"DESK_PUBLIC_URL": url}).items():
        monkeypatch.setenv(setting, value)
    auth = parse_args([]).auth
    assert auth is not None
    assert auth.public_url == "https://desk.example"


def test_an_email_address_on_the_allowlist_is_refused_and_not_repeated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for setting, value in (AUTHKIT | {"DESK_ALLOWED_USERS": "someone@mail.example"}).items():
        monkeypatch.setenv(setting, value)
    error = refusal(capsys)
    assert "not email addresses" in error
    assert "someone" not in error


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        ([*IN_THE_CONTAINER, "--auth", "off"], "auth: OFF."),
        (
            ["--auth-issuer", "https://auth.example", "--public-url", "https://desk.example"]
            + ["--allowed-users", "user_1"],
            "auth: required, from https://auth.example, for 1 allowed user(s)",
        ),
    ],
)
def test_check_says_what_auth_would_be_and_serves_nothing(
    argv: list[str],
    said: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_run(app: object, **options: object) -> None:
        raise AssertionError("it served")

    monkeypatch.setattr(desk_main.uvicorn, "run", fake_run)
    main([*argv, "--check"])
    error = capsys.readouterr().err
    assert said in error
    assert "user_1" not in error
