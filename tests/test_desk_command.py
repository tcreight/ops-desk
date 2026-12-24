"""`uv run desk`: the one command that runs the Desk locally."""

from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path

import pytest

from ops_desk.desk.__main__ import main, parse_args


def test_desk_is_an_installed_command() -> None:
    (script,) = entry_points(group="console_scripts", name="desk")
    assert script.value == "ops_desk.desk.__main__:main"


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


def test_a_bad_scenario_stops_the_desk_before_it_serves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\n")
    with pytest.raises(SystemExit) as raised:
        main(["--scenario", str(bad)])
    assert raised.value.code == 2
    assert "seed: Field required" in capsys.readouterr().err
