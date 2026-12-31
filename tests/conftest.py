"""Fixtures every test module shares. Plain helpers are in tests/helpers.py."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from ops_desk.desk.database import DATABASE_VARIABLE, Database
from ops_desk.desk.migrate import migrate
from tests.throwaway_postgres import new_database, throwaway_server

# Before anything imports it, so a failed assert in a helper explains itself too.
pytest.register_assert_rewrite("tests.helpers")


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only, the loop uvicorn serves the Desk on."""
    return "asyncio"


@pytest.fixture(autouse=True)
def no_real_logins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the On-call agent away from the developer's own Desk logins."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # For a test that doesn't pass the variable above on.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ONCALL_DESK_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test away from a database the developer's shell knows about."""
    for name in [name for name in os.environ if name.startswith("PG")]:
        monkeypatch.delenv(name)
    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)


@pytest.fixture(scope="session")
def postgres_server() -> Iterator[str]:
    with throwaway_server(os.environ) as server:
        yield server


@pytest.fixture
def empty_database(postgres_server: str) -> Iterator[Database]:
    with new_database(postgres_server) as database:
        yield database


@pytest.fixture
def database(empty_database: Database) -> Database:
    """A throwaway database with the Desk's schema."""
    migrate(empty_database)
    return empty_database
