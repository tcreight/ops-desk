"""Fixtures every test module shares. Plain helpers are in tests/helpers.py."""

from __future__ import annotations

import logging
import os
import sys
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

from ops_desk import tracing
from ops_desk.desk.database import DATABASE_VARIABLE, Database
from ops_desk.desk.migrate import migrate
from tests.throwaway_postgres import new_database, throwaway_server

# Before anything imports it, so a failed assert in a helper explains itself too.
pytest.register_assert_rewrite("tests.helpers")


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only, the loop uvicorn serves the Desk on."""
    return "asyncio"


@pytest.fixture(scope="session", autouse=True)
def no_real_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Give the whole run a home of its own, so that no test can write to the real one.

    Session-wide, so it also covers code that ignores XDG_STATE_HOME, wider
    fixtures and the processes that tests start.
    """
    home = tmp_path_factory.mktemp("home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(home))
        patch.setenv("USERPROFILE", str(home))
        patch.setenv("XDG_STATE_HOME", str(home / ".local" / "state"))
        yield


@pytest.fixture(autouse=True)
def logging_as_it_was() -> Iterator[None]:
    """Undo `logs.configure`, which every run of a command calls."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    hooks = (sys.excepthook, threading.excepthook, sys.unraisablehook, warnings.showwarning)
    yield
    root.setLevel(level)
    # pytest changes its own handlers between a test and its teardown.
    root.handlers[:] = [
        handler
        for handler in root.handlers
        if handler in handlers or not type(handler).__module__.startswith("ops_desk")
    ]
    sys.excepthook, threading.excepthook, sys.unraisablehook, warnings.showwarning = hooks


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's own tracing backend out of the tests, and stop any they start."""
    for name in [name for name in os.environ if name.startswith("OTEL_")]:
        monkeypatch.delenv(name)
    yield
    with tracing.flushed_at_the_end():
        pass


@pytest.fixture(autouse=True)
def no_real_logins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the On-call agent away from the developer's own Desk logins."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("ONCALL_DESK_TOKEN", raising=False)
    monkeypatch.delenv("ONCALL_LOG_LEVEL", raising=False)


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
