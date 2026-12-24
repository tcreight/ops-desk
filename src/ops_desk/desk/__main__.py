"""Run the Desk locally: `uv run desk` (or `python -m ops_desk.desk`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import uvicorn

from ops_desk.desk.app import create_app
from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.simulated import SimulatedLab


@dataclass(frozen=True)
class DeskArgs:
    host: str
    port: int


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
    namespace = parser.parse_args(argv)
    # argparse hands back untyped attributes; copy them into a typed record.
    return DeskArgs(host=str(namespace.host), port=int(namespace.port))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # The Simulated lab is the only backend (ADR-0001). Issue #4 adds a
    # choice of Scenario; until then the Desk serves the Base rack.
    app = create_app(SimulatedLab(BASE_RACK))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
