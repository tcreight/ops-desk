"""Investigate one Incident: `uv run oncall` (see README)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from ops_desk.oncall.claude import ClaudeModel, api_key_from
from ops_desk.oncall.config import (
    DEFAULT_DESK_URL,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MODEL,
    MIN_TOOL_CALLS,
    AgentConfig,
)
from ops_desk.oncall.desk_client import connect_to_desk
from ops_desk.oncall.errors import CannotInvestigateError
from ops_desk.oncall.investigate import investigate
from ops_desk.oncall.model import Model
from ops_desk.oncall.records import Investigation
from ops_desk.oncall.report import render

EXIT_NO_FINDING = 1
EXIT_NOT_STARTED = 2
# What a shell reports for a command stopped with Ctrl-C.
EXIT_INTERRUPTED = 130


@dataclass(frozen=True)
class OncallArgs:
    desk_url: str
    # None means the Desk's only Incident.
    incident_id: str | None
    config: AgentConfig


def _tool_call_limit(text: str) -> int:
    limit = int(text)
    if limit < MIN_TOOL_CALLS:
        raise argparse.ArgumentTypeError(f"must be at least {MIN_TOOL_CALLS}")
    return limit


def parse_args(argv: Sequence[str] | None = None) -> OncallArgs:
    parser = argparse.ArgumentParser(
        prog="oncall",
        description="Investigate one Incident on a Desk and print a Finding. "
        "The model's API key is read from ANTHROPIC_API_KEY.",
    )
    parser.add_argument(
        "--desk", default=DEFAULT_DESK_URL, help="the Desk's MCP endpoint (default: %(default)s)"
    )
    parser.add_argument(
        "--incident",
        default=None,
        help="id of the Incident; needed only when the Desk has more than one",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Claude model id (default: %(default)s)"
    )
    parser.add_argument(
        "--max-tool-calls",
        type=_tool_call_limit,
        default=DEFAULT_MAX_TOOL_CALLS,
        help="most tool calls the agent may make, including the one that reads the Incident (default: %(default)s)",
    )
    namespace = parser.parse_args(argv)
    # argparse hands back untyped attributes; copy them into a typed record.
    incident_id: str | None = namespace.incident
    return OncallArgs(
        desk_url=str(namespace.desk),
        incident_id=incident_id,
        config=AgentConfig(
            model=str(namespace.model), max_tool_calls=int(namespace.max_tool_calls)
        ),
    )


async def investigate_on_desk(args: OncallArgs, model: Model) -> Investigation:
    async with connect_to_desk(args.desk_url) as desk:
        return await investigate(args.incident_id, desk, model, args.config)


async def _investigate_with_claude(args: OncallArgs, api_key: str) -> Investigation:
    async with ClaudeModel(args.config.model, api_key) as model:
        return await investigate_on_desk(args, model)


def _print(investigation: Investigation) -> None:
    try:
        sys.stdout.write(render(investigation))
        sys.stdout.flush()
    except KeyboardInterrupt:
        # The record is finished and paid for. There's no telling how much of
        # it got out, so print it again in full; a second Ctrl-C does stop it.
        sys.stdout.write("\n" + render(investigation))
        sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        api_key = api_key_from(os.environ)
        investigation = asyncio.run(_investigate_with_claude(args, api_key))
        _print(investigation)
    except CannotInvestigateError as error:
        sys.stderr.write(f"oncall: {error}\n")
        raise SystemExit(EXIT_NOT_STARTED) from error
    except KeyboardInterrupt as error:
        # Ctrl-C before there was an Incident to record anything about, or a
        # second one while the agent was closing its connections or printing.
        sys.stderr.write("oncall: interrupted\n")
        raise SystemExit(EXIT_INTERRUPTED) from error
    if investigation.finding is None:
        raise SystemExit(EXIT_NO_FINDING)


if __name__ == "__main__":
    main()
