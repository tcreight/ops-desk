"""The Desk's Postgres: where it is, and how to connect to it safely.

The connection string holds a password. Nothing here logs it, puts it in an
error or shows it in a repr. psycopg's own messages can quote it, so they never
leave this package: use `describe` instead.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping
from dataclasses import dataclass, field

import certifi
import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo

DATABASE_VARIABLE = "DESK_DATABASE_URL"

# Neon's compute scales to zero too, and the first connection wakes it. That
# usually takes well under a second.
CONNECT_TIMEOUT_SECONDS = 10


class DatabaseSettingsError(ValueError):
    """The connection string can't be used. The message doesn't quote it."""


@dataclass(frozen=True)
class Database:
    # Out of the repr, because it has the password in it.
    conninfo: str = field(repr=False)

    def connect(self) -> psycopg.Connection:
        # No automatic prepared statements: they outlive a transaction, and
        # behind Neon's pooler the next one may be on another session.
        return psycopg.connect(self.conninfo, prepare_threshold=None)

    async def connect_async(self) -> psycopg.AsyncConnection:
        return await psycopg.AsyncConnection.connect(self.conninfo, prepare_threshold=None)


def database_from(environment: Mapping[str, str]) -> Database | None:
    """The database in DESK_DATABASE_URL, or None if there is none."""
    url = environment.get(DATABASE_VARIABLE, "").strip()
    if not url:
        return None
    try:
        given = conninfo_to_dict(url)
    except psycopg.Error:
        # Not chained: libpq's message quotes the string.
        raise DatabaseSettingsError(
            f"{DATABASE_VARIABLE} is not a Postgres connection string, "
            "such as postgresql://user:password@host/database"
        ) from None
    host = str(given.get("host") or "")
    if not host or not given.get("dbname"):
        raise DatabaseSettingsError(f"{DATABASE_VARIABLE} must name a host and a database")
    settings = {
        **given,
        "connect_timeout": CONNECT_TIMEOUT_SECONDS,
        "application_name": "ops-desk",
    }
    if not is_on_this_machine(given):
        # Neon's own string says `require`, which encrypts but would accept any
        # certificate. This checks that it is Neon's.
        settings |= {"sslmode": "verify-full", "sslrootcert": certifi.where()}
    return Database(make_conninfo("", **settings))


def is_on_this_machine(settings: Mapping[str, object]) -> bool:
    """Whether every address in these connection settings is a socket or loopback."""
    addresses = f"{settings.get('host') or ''},{settings.get('hostaddr') or ''}".split(",")
    return all(map(_is_local, filter(None, addresses)))


def _is_local(host: str) -> bool:
    if host.startswith("/") or host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# libpq gives a failed connection no code, only a message that names the host and
# the user. These are the parts of it that say what to fix and are safe to show.
_KNOWN_CAUSES = (
    "password authentication failed",
    "certificate verify failed",
    "does not match host name",
    "failed to resolve host",
    "connection refused",
    "timeout expired",
    "does not exist",
)


def describe(error: psycopg.Error) -> str:
    """What went wrong, with nothing from the connection string or the data in it."""
    message = str(error).lower()
    causes = [cause for cause in _KNOWN_CAUSES if cause in message]
    return ", ".join([type(error).__name__, f"SQLSTATE {error.sqlstate or 'none'}", *causes])
