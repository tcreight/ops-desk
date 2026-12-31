"""Bring the database's schema up to date: `desk --migrate`.

Each migration is one numbered SQL file in `migrations/`, applied once and never
edited afterwards. Fly runs this before it starts a new version, while the old
version is still serving, so a migration must leave the old version working.

All of it is one transaction behind one lock, so a failure changes nothing, a
second run finds nothing to do, and two runs at once take turns. The lock ends
with the transaction, which also makes this safe through Neon's pooler.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files

import psycopg

from ops_desk.desk.database import Database

# Any number, as long as nothing else in this database uses it.
_LOCK = 7_016_011

_FILE_NAME = re.compile(r"(\d{4})_[a-z0-9_]+\.sql")

_HISTORY = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version integer PRIMARY KEY,
    name text NOT NULL,
    sha256 text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(Exception):
    """The schema can't be brought up to date. Nothing was changed."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.sql).hexdigest()


def packaged_migrations() -> tuple[Migration, ...]:
    found: list[Migration] = []
    for entry in (files("ops_desk.desk") / "migrations").iterdir():
        if match := _FILE_NAME.fullmatch(entry.name):
            found.append(Migration(int(match[1]), entry.name, entry.read_bytes()))
    return tuple(sorted(found, key=lambda migration: migration.version))


def migrate(
    database: Database, migrations: Sequence[Migration] | None = None
) -> tuple[Migration, ...]:
    """Apply what is missing, in order, and return what was applied."""
    migrations = packaged_migrations() if migrations is None else migrations
    with database.connect() as connection:
        # For the lock below and for tables a running Desk is using.
        connection.execute("SET LOCAL lock_timeout = '60s'")
        connection.execute("SELECT pg_advisory_xact_lock(%s)", [_LOCK])
        connection.execute(_HISTORY)
        applied = dict[int, str](
            connection.execute("SELECT version, sha256 FROM schema_migrations").fetchall()
        )
        # A version this Desk doesn't know is fine: an older one is being
        # deployed again, and migrations leave older versions working.
        missing = [m for m in migrations if m.version not in applied]
        for migration in migrations:
            if applied.get(migration.version, migration.sha256) != migration.sha256:
                raise MigrationError(
                    f"{migration.name} has changed since it was applied; "
                    "undo that and add a new migration instead"
                )
        for migration in missing:
            _apply(connection, migration)
    return tuple(missing)


def _apply(connection: psycopg.Connection, migration: Migration) -> None:
    try:
        connection.execute(migration.sql)
    except psycopg.Error as error:
        # The server's own message is about the SQL in this repo, not a secret.
        raise MigrationError(
            f"{migration.name} failed: {error.diag.message_primary or type(error).__name__}"
        ) from None
    connection.execute(
        "INSERT INTO schema_migrations (version, name, sha256) VALUES (%s, %s, %s)",
        [migration.version, migration.name, migration.sha256],
    )
