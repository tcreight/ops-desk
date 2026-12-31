"""Investigate one Incident: `uv run oncall` (see README)."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from ops_desk import logs, tracing
from ops_desk.oncall.claude import ClaudeModel, api_key_from
from ops_desk.oncall.config import (
    DEFAULT_DESK_URL,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MODEL,
    MAX_TOOL_CALLS,
    MIN_TOOL_CALLS,
    AgentConfig,
)
from ops_desk.oncall.desk_client import connect_to_desk
from ops_desk.oncall.desk_login import NEW_LOGIN_FLAG, TOKEN_VARIABLE, DeskLogin, desk_login
from ops_desk.oncall.desk_report import report_to_desk
from ops_desk.oncall.errors import CannotInvestigateError
from ops_desk.oncall.investigate import investigate
from ops_desk.oncall.model import Model
from ops_desk.oncall.records import Investigation
from ops_desk.oncall.report import render

EXIT_NO_FINDING = 1
EXIT_NOT_STARTED = 2
# There is a Finding, but the Desk should have stored the Investigation and didn't, or
# never said that it did.
EXIT_NOT_STORED = 3
# What a shell reports for a command stopped with Ctrl-C.
EXIT_INTERRUPTED = 130


@dataclass(frozen=True)
class OncallArgs:
    desk_url: str
    # None means the Desk's only Incident.
    incident_id: str | None
    config: AgentConfig
    # Forget the login kept for this Desk and ask for another.
    new_login: bool = False
    # Quiet by default: what a person wants is the Finding.
    log_level: int = logging.WARNING


def _tool_call_limit(text: str) -> int:
    limit = int(text)
    if not MIN_TOOL_CALLS <= limit <= MAX_TOOL_CALLS:
        raise argparse.ArgumentTypeError(f"must be from {MIN_TOOL_CALLS} to {MAX_TOOL_CALLS}")
    return limit


def parse_args(argv: Sequence[str] | None = None) -> OncallArgs:
    parser = argparse.ArgumentParser(
        prog="oncall",
        description="Investigate one Incident on a Desk and print a Finding. "
        "The model's API key is read from ANTHROPIC_API_KEY. If the Desk asks for a login, "
        f"the agent opens a browser, or uses the access token in {TOKEN_VARIABLE}.",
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
    parser.add_argument(
        NEW_LOGIN_FLAG,
        action="store_true",
        help="forget the login kept for this Desk and log in again, such as with another account",
    )
    logs.add_level_option(parser, "ONCALL_LOG_LEVEL", default="warning")
    namespace = parser.parse_args(argv)
    # argparse hands back untyped attributes; copy them into a typed record.
    incident_id: str | None = namespace.incident
    return OncallArgs(
        desk_url=str(namespace.desk),
        incident_id=incident_id,
        config=AgentConfig(
            model=str(namespace.model), max_tool_calls=int(namespace.max_tool_calls)
        ),
        new_login=bool(namespace.new_login),
        log_level=int(namespace.log_level),
    )


async def investigate_on_desk(
    args: OncallArgs,
    model: Model,
    login: DeskLogin | None = None,
    keep: Callable[[Investigation], None] = lambda _: None,
) -> Investigation:
    """Run one Investigation. `keep` gets the record before the connection closes."""
    async with connect_to_desk(args.desk_url, login) as desk:
        investigation = await investigate(args.incident_id, desk, model, args.config)
        keep(investigation)
        return investigation


async def _investigate_with_claude(
    args: OncallArgs, api_key: str, login: DeskLogin, keep: Callable[[Investigation], None]
) -> None:
    async with ClaudeModel(args.config.model, api_key) as model:
        await investigate_on_desk(args, model, login, keep)


def _at_a_terminal() -> bool:
    # Not stdout: a person may well pipe the Finding somewhere.
    return sys.stderr.isatty()


def _log_in(args: OncallArgs) -> DeskLogin:
    return desk_login(os.environ, args.desk_url, may_ask=_at_a_terminal(), new_login=args.new_login)


def _run(args: OncallArgs, api_key: str, login: DeskLogin) -> Investigation:
    """Run the Investigation. Once there is a record, nothing that goes wrong loses it."""
    finished: list[Investigation] = []
    try:
        asyncio.run(_investigate_with_claude(args, api_key, login, finished.append))
    except KeyboardInterrupt, Exception:
        # With a record, only closing the connections was cut short or failed.
        if not finished:
            raise
    return finished[0]


def _print(investigation: Investigation) -> None:
    try:
        try:
            sys.stdout.write(render(investigation))
            sys.stdout.flush()
        except KeyboardInterrupt:
            # The record is finished and paid for. There's no telling how much
            # of it got out, so print it again in full; a second Ctrl-C does
            # stop it.
            sys.stdout.write("\n" + render(investigation))
            sys.stdout.flush()
    except BrokenPipeError:
        # The reader has seen enough, as in `oncall | head -1`. Python flushes
        # stdout again on exit, so give it somewhere to go.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)


def _say_it_is_reporting() -> None:
    sys.stderr.write(
        "\noncall: still reporting the Investigation to the Desk. Ctrl-C stops waiting.\n"
    )


def _is_on_this_machine(desk_url: str) -> bool:
    host = urlsplit(desk_url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


@tracing.flushed_at_the_end()
def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    # To stderr. Stdout has the record of the Investigation, and nothing else.
    logs.configure("oncall", args.log_level)
    tracing.configure("oncall")
    try:
        api_key = api_key_from(os.environ)
        login = _log_in(args)
        investigation = _run(args, api_key, login)
        # Printed first, so that nothing about storing it can get in the way.
        _print(investigation)
    except CannotInvestigateError as error:
        sys.stderr.write(f"oncall: {error}\n")
        raise SystemExit(EXIT_NOT_STARTED) from error
    except KeyboardInterrupt as error:
        # Ctrl-C before there was an Incident to record anything about, or a
        # second one while printing.
        sys.stderr.write("oncall: interrupted\n")
        raise SystemExit(EXIT_INTERRUPTED) from error
    outcome = report_to_desk(investigation, args.desk_url, login, on_wait=_say_it_is_reporting)
    if outcome.status != "no_storage" or not _is_on_this_machine(args.desk_url):
        # A local Desk seldom has storage, so there it is no news.
        sys.stderr.write(f"\noncall: {outcome.message}\n")
    if investigation.finding is None:
        raise SystemExit(EXIT_NO_FINDING)
    if outcome.status == "failed":
        raise SystemExit(EXIT_NOT_STORED)


if __name__ == "__main__":
    main()
