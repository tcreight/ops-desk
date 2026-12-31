"""An empty Postgres database for each test that wants one, never a real one.

CI gives the tests a service container (OPS_DESK_TEST_POSTGRES in ci.yml).
Elsewhere they start their own server from a wheel that bundles Postgres, on a
unix socket in a temporary directory.

Each test gets a new database under a random name and that database is dropped
again, so nothing that was there before is ever read or changed.
"""

from __future__ import annotations

import secrets
import shutil
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from ops_desk.desk.database import Database, is_on_this_machine

SERVER_VARIABLE = "OPS_DESK_TEST_POSTGRES"
# The server's database must have this name, so that pointing the variable at
# some other database by mistake stops the tests.
THROWAWAY_NAME = "ops_desk_throwaway"
# Neon's default for a new project, and what CI runs.
POSTGRES_VERSION = 18


def refuse_unless_throwaway(conninfo: str) -> None:
    settings = conninfo_to_dict(conninfo)
    if not is_on_this_machine(settings) or settings.get("dbname") != THROWAWAY_NAME:
        # Doesn't quote it. It may be a real one.
        raise pytest.UsageError(
            f"{SERVER_VARIABLE} must be a server on this machine and a database named "
            f"{THROWAWAY_NAME}, so that tests never touch a real one"
        )


@contextmanager
def throwaway_server(environment: Mapping[str, str]) -> Generator[str]:
    """Yield the connection string of a server the tests may use."""
    if given := environment.get(SERVER_VARIABLE):
        refuse_unless_throwaway(given)
        yield given
    elif environment.get("CI"):
        pytest.fail(f"CI must set {SERVER_VARIABLE}: database tests are never skipped there")
    elif find_spec("pixeltable_pgserver") is None:
        pytest.skip(f"no Postgres here: run `uv sync`, or set {SERVER_VARIABLE}")
    else:
        with _bundled_server() as conninfo:
            yield conninfo


@contextmanager
def _bundled_server() -> Generator[str]:
    # Here and not at the top: there is no wheel of it for every machine.
    from pixeltable_pgserver import get_server  # pyright: ignore[reportPrivateImportUsage]

    # Not pytest's tmp_path: a socket's path can be at most about 100 characters.
    directory = Path(tempfile.mkdtemp(prefix="ops-desk-pg-"))
    try:
        server = get_server(directory, cleanup_mode="stop", postgres_version=POSTGRES_VERSION)
        try:
            yield server.get_uri()
        finally:
            server.cleanup()
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@contextmanager
def new_database(server: str) -> Generator[Database]:
    name = f"ops_desk_test_{secrets.token_hex(6)}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield Database(make_conninfo(server, dbname=name))
        finally:
            # FORCE: a test that failed may have left a connection open.
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
