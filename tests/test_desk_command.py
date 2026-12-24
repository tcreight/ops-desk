"""`uv run desk`: the one command that runs the Desk locally."""

from __future__ import annotations

from importlib.metadata import entry_points

from ops_desk.desk.__main__ import parse_args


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
