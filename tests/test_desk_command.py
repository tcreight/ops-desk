"""`uv run desk`: the one command that runs the Desk locally."""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path

import pytest

from ops_desk.desk import __main__ as desk_main
from ops_desk.desk.__main__ import main, parse_args
from ops_desk.lab.scenario import SCENARIOS
from ops_desk.lab.simulated import SimulatedLab


def test_desk_is_an_installed_command() -> None:
    (script,) = entry_points(group="console_scripts", name="desk")
    assert script.value == "ops_desk.desk.__main__:main"


@pytest.fixture(autouse=True)
def no_desk_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own DESK_ settings out of these tests."""
    monkeypatch.delenv("DESK_SCENARIO", raising=False)
    monkeypatch.delenv("DESK_ALLOWED_HOSTS", raising=False)


def test_defaults_to_localhost_8000() -> None:
    # Localhost only by default: a local Desk should never listen on the LAN
    # unless asked to.
    args = parse_args([])
    assert (args.host, args.port) == ("127.0.0.1", 8000)


def test_host_and_port_can_be_chosen() -> None:
    args = parse_args(["--host", "0.0.0.0", "--port", "9000"])
    assert (args.host, args.port) == ("0.0.0.0", 9000)


def test_serves_the_packaged_base_scenario_by_default() -> None:
    assert parse_args([]).scenario is None


def test_a_scenario_file_can_be_chosen() -> None:
    assert parse_args(["--scenario", "lab.yaml"]).scenario == Path("lab.yaml")


@pytest.mark.parametrize("name", ["base", "failing-disk", "reshaped-rack"])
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
    assert "base, failing-disk, reshaped-rack" in error


def test_the_environment_configures_the_desk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESK_SCENARIO", "failing-disk")
    monkeypatch.setenv("DESK_ALLOWED_HOSTS", "desk.example, rack.example:8000,")
    args = parse_args([])
    assert args.scenario == SCENARIOS / "failing-disk.yaml"
    assert args.allowed_hosts == ("desk.example", "rack.example:8000")


def test_a_flag_beats_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DESK_SCENARIO", "failing-disk")
    monkeypatch.setenv("DESK_ALLOWED_HOSTS", "desk.example")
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
        pass

    monkeypatch.setattr(desk_main, "create_app", fake_create_app)
    monkeypatch.setattr(desk_main.uvicorn, "run", fake_run)
    main(["--scenario", str(chosen)])
    (lab,) = served
    assert lab.scenario.name == "chosen"
