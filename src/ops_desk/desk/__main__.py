"""Run the Desk: `uv run desk` (or `python -m ops_desk.desk`).

The container image runs the same command. It is configured with the `DESK_`
environment variables, which stand in for the flags of the same name.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn

from ops_desk import logs, tracing
from ops_desk.desk.app import create_app
from ops_desk.desk.auth import (
    AuthMode,
    AuthSettings,
    AuthSettingsError,
    choose_auth,
    reachable_by_others,
)
from ops_desk.desk.investigation_routes import why_not_storing
from ops_desk.desk.slow_readers import DropsSlowReaders
from ops_desk.desk.storage_command import describe_storage, open_store, run_migrations
from ops_desk.lab.scenario import BASE_SCENARIO, ScenarioError, load_scenario, packaged_scenarios
from ops_desk.lab.simulated import SimulatedLab

# How long open requests get to finish after SIGTERM. Must stay below
# kill_timeout in fly.toml, or Fly kills the Desk before it has shut down.
SHUTDOWN_TIMEOUT_SECONDS = 5

# A hostname or bracketed IPv6 address, with an optional port or `:*` for any.
_ALLOWED_HOST = re.compile(r"([A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\])(:([0-9]+|\*))?")


@dataclass(frozen=True)
class DeskArgs:
    host: str
    port: int
    # None means the packaged base Scenario.
    scenario: Path | Traversable | None
    # Public hostnames the Desk is reached by, besides localhost.
    allowed_hosts: tuple[str, ...]
    # None means anyone who can reach the Desk may use it.
    auth: AuthSettings | None
    # Check the settings and stop.
    check: bool = False
    # Bring the database's schema up to date and stop.
    migrate: bool = False
    log_level: int = logging.INFO


def _scenario(value: str) -> Path | Traversable:
    """A Scenario file, or a packaged Scenario by its bare name."""
    path = Path(value)
    if "/" in value or path.name != value or path.suffix:
        return path
    packaged = packaged_scenarios()
    if value not in packaged:
        raise argparse.ArgumentTypeError(
            f"no packaged Scenario named {value!r}; there are: {', '.join(packaged)}"
            " (for a file, give its .yaml name or a path)"
        )
    return packaged[value]


def _allowed_hosts(value: str) -> tuple[str, ...]:
    """Comma-separated hostnames. Refuses one that could never match a Host header."""
    hosts = _comma_separated(value)
    for host in hosts:
        if not _ALLOWED_HOST.fullmatch(host):
            raise argparse.ArgumentTypeError(
                f"{host!r} is not a hostname, such as desk.example or desk.example:8000"
            )
    return hosts


def _comma_separated(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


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
        type=_scenario,
        # argparse passes a default that is a string through `type` too. An
        # empty variable counts as unset.
        default=os.environ.get("DESK_SCENARIO") or None,
        help="packaged Scenario name, or a Scenario file, to serve"
        " (default: $DESK_SCENARIO, else the packaged base Scenario)",
    )
    parser.add_argument(
        "--allowed-hosts",
        type=_allowed_hosts,
        default=os.environ.get("DESK_ALLOWED_HOSTS", ""),
        help="comma-separated public hostnames clients reach the Desk by, besides"
        " localhost (default: $DESK_ALLOWED_HOSTS)",
    )
    parser.add_argument(
        "--auth",
        choices=("required", "off"),
        default=os.environ.get("DESK_AUTH") or None,
        help="'off' serves anyone who can reach the Desk. Needed only to serve other machines"
        " without auth: a Desk that listens on this machine alone needs none"
        " (default: $DESK_AUTH, else required once it is configured)",
    )
    parser.add_argument(
        "--auth-issuer",
        default=os.environ.get("DESK_AUTH_ISSUER", ""),
        help="WorkOS AuthKit domain, as https://<name>.authkit.app (default: $DESK_AUTH_ISSUER)",
    )
    parser.add_argument(
        "--public-url",
        default=os.environ.get("DESK_PUBLIC_URL", ""),
        help="the Desk's own address as clients see it, without /mcp; tokens must be issued"
        " for it (default: $DESK_PUBLIC_URL)",
    )
    parser.add_argument(
        "--allowed-users",
        type=_comma_separated,
        default=os.environ.get("DESK_ALLOWED_USERS", ""),
        help="comma-separated WorkOS user ids that may use the Desk (default: $DESK_ALLOWED_USERS)",
    )
    parser.add_argument(
        "--check", action="store_true", help="check the settings and stop, without serving"
    )
    parser.add_argument(
        "--migrate",
        action="store_true",
        help="bring the database in $DESK_DATABASE_URL up to date and stop, without serving."
        " Does nothing if there is none",
    )
    logs.add_level_option(parser, "DESK_LOG_LEVEL", default="info")
    namespace = parser.parse_args(argv)
    # argparse hands back untyped attributes; copy them into a typed record.
    scenario: Path | Traversable | None = namespace.scenario
    allowed_hosts: tuple[str, ...] = namespace.allowed_hosts
    allowed_users: tuple[str, ...] = namespace.allowed_users
    # argparse doesn't check a default against `choices`.
    mode: AuthMode | None = namespace.auth
    if mode not in (None, "required", "off"):
        parser.error("DESK_AUTH must be 'required' or 'off'")
    host = str(namespace.host)
    if namespace.migrate:
        # It serves nobody, so who may use the Desk doesn't matter.
        return DeskArgs(host, int(namespace.port), scenario, allowed_hosts, auth=None, migrate=True)
    try:
        auth = choose_auth(
            mode,
            issuer=str(namespace.auth_issuer).strip(),
            public_url=str(namespace.public_url).strip(),
            allowed_users=allowed_users,
            listen_on=host,
            allowed_hosts=allowed_hosts,
        )
    except AuthSettingsError as error:
        parser.error(str(error))
    if auth is not None:
        # Clients can't reach it by any other name, so don't ask for it twice.
        allowed_hosts = (*allowed_hosts, urlsplit(auth.public_url).netloc)
    return DeskArgs(
        host=host,
        port=int(namespace.port),
        scenario=scenario,
        allowed_hosts=allowed_hosts,
        auth=auth,
        check=bool(namespace.check),
        log_level=int(namespace.log_level),
    )


def _describe_auth(auth: AuthSettings | None) -> str:
    if auth is None:
        return "auth: OFF. Anyone who can reach this Desk can use it."
    # The number of users, not who they are.
    return f"auth: required, from {auth.issuer}, for {len(auth.allowed_users)} allowed user(s)"


def _configure_tracing(args: DeskArgs, scenario: str) -> None:
    """Trace tool calls if an OTLP endpoint is set, but not for just anybody.

    Every span may cost money. On a Desk that serves strangers, they could run up
    the bill or use up a free allowance.
    """
    if args.auth is None and reachable_by_others(args.host, args.allowed_hosts):
        if tracing.endpoint_from(os.environ):
            logs.get_logger("ops_desk.desk").warning(
                "tracing not started", reason="anyone can use this desk"
            )
        return
    tracing.configure("desk", scenario=scenario)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.migrate:
        run_migrations(os.environ)
        return
    # Load before serving: a bad Scenario stops the Desk with the field at
    # fault, rather than starting a Desk that can't answer.
    try:
        scenario = load_scenario(args.scenario or BASE_SCENARIO)
    except ScenarioError as error:
        sys.stderr.write(f"{error}\n")
        raise SystemExit(2) from error
    store = open_store(os.environ, scenario.name)
    if args.check:
        sys.stderr.write(f"{_describe_auth(args.auth)}\n{describe_storage(store, args.auth)}\n")
        return
    # Up to here the command answers whoever ran it, in plain text. From here on
    # it is a service, and everything it writes is a log line.
    logs.configure("desk", args.log_level, scenario=scenario.name)
    _configure_tracing(args, scenario.name)
    logs.get_logger("ops_desk.desk").log(
        logging.INFO if args.auth else logging.WARNING,
        "desk starting",
        host=args.host,
        port=args.port,
        auth="required" if args.auth else "off",
        # The number of users, not who they are.
        allowed_users=len(args.auth.allowed_users) if args.auth else None,
        storage="off" if why_not_storing(store, has_auth=args.auth is not None) else "on",
        tracing="on" if tracing.is_on() else "off",
    )
    # The Simulated lab is the only backend (ADR-0001). The Desk serves the
    # Scenario it was started with, and only that one.
    app = create_app(
        SimulatedLab(scenario), allowed_hosts=args.allowed_hosts, auth=args.auth, store=store
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        http=DropsSlowReaders,
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS,
        # Keeps the logging set up above. The Desk logs its own requests
        # (request_log.py) and has no WebSockets, whose log lines would have the
        # query string.
        log_config=None,
        access_log=False,
        ws="none",
    )


if __name__ == "__main__":
    main()
