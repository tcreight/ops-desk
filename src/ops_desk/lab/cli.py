"""The `scenario` command: `uv run scenario render <file>`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ops_desk.lab.render import render
from ops_desk.lab.scenario import ScenarioError, load_scenario
from ops_desk.lab.simulated import SimulatedLab


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scenario", description="Work with Scenario files.")
    commands = parser.add_subparsers(dest="command", required=True)
    render_parser = commands.add_parser(
        "render", help="print the Scenario's generated state as JSON"
    )
    render_parser.add_argument("file", type=Path, help="the Scenario file")
    namespace = parser.parse_args(argv)
    path: Path = namespace.file

    try:
        lab = SimulatedLab(load_scenario(path))
    except ScenarioError as error:
        # A clear message, not a traceback: the error already names the field.
        sys.stderr.write(f"{error}\n")
        raise SystemExit(2) from error
    sys.stdout.write(render(lab))


if __name__ == "__main__":
    main()
