"""The storage half of the `desk` command: settings, start-up message, `--migrate`."""

from __future__ import annotations

import sys
from collections.abc import Mapping

import psycopg

from ops_desk.desk.auth import AuthSettings
from ops_desk.desk.database import DATABASE_VARIABLE, DatabaseSettingsError, database_from, describe
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.desk.migrate import MigrationError, migrate


def open_store(environment: Mapping[str, str], scenario: str) -> InvestigationStore | None:
    """Where to store Investigations, if anywhere. Doesn't connect.

    A Desk whose database is down should still serve its tools, so the first
    report finds that out, not the start.
    """
    try:
        database = database_from(environment)
    except DatabaseSettingsError as error:
        sys.stderr.write(f"{error}\n")
        # Not chained, like every other error about the connection string.
        raise SystemExit(2) from None
    return InvestigationStore(database, scenario) if database else None


def describe_storage(store: InvestigationStore | None, auth: AuthSettings | None) -> str:
    if store is None:
        return f"storage: OFF. {DATABASE_VARIABLE} is not set, so no Investigation is stored."
    if auth is None:
        return "storage: OFF. Without auth, nobody may store an Investigation."
    return "storage: on"


def run_migrations(environment: Mapping[str, str]) -> None:
    """Fly runs this before each deploy, so a failure must exit with an error."""
    try:
        database = database_from(environment)
        if database is None:
            sys.stderr.write(
                f"migrate: {DATABASE_VARIABLE} is not set, so there is nothing to do\n"
            )
            return
        applied = migrate(database)
    except (DatabaseSettingsError, MigrationError) as error:
        sys.stderr.write(f"migrate: {error}\n")
        raise SystemExit(1) from None
    except psycopg.Error as error:
        # Not its own message, which names the host and the user.
        sys.stderr.write(f"migrate: can't use the database ({describe(error)})\n")
        raise SystemExit(1) from None
    names = ", ".join(migration.name for migration in applied) or "nothing to do"
    sys.stderr.write(f"migrate: {names}\n")
