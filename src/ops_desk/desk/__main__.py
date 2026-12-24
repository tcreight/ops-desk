"""Run the Desk locally: `uv run desk` (or `python -m ops_desk.desk`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import uvicorn

from ops_desk.desk.app import create_app
from ops_desk.lab.scenario import BASE_SCENARIO, ScenarioError, load_scenario
from ops_desk.lab.simulated import SimulatedLab


@dataclass(frozen=True)
class DeskArgs:
    host: str
    port: int
    # None means the packaged base Scenario.
    scenario: Path | None


def parse_args(argv: Sequence[str] | None = None) -> DeskArgs:
    parser = argparse.ArgumentParser(
        prog="desk", description="Serve the Desk's MCP tools over streamable HTTP."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: %(default)s)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="port to listen on (default: %(default)s)"
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=None,
        help="Scenario file to serve (default: the packaged base Scenario)",
    )
    namespace = parser.parse_args(argv)
    # argparse hands back untyped attributes; copy them into a typed record.
    scenario: Path | None = namespace.scenario
    return DeskArgs(host=str(namespace.host), port=int(namespace.port), scenario=scenario)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # Load before serving: a bad Scenario stops the Desk with the field at
    # fault, rather than starting a Desk that can't answer.
    try:
        scenario = load_scenario(args.scenario or BASE_SCENARIO)
    except ScenarioError as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(2) from error
    # The Simulated lab is the only backend (ADR-0001). The Desk serves the
    # Scenario it was started with, and only that one.
    app = create_app(SimulatedLab(scenario))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
