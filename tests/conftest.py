"""Fixtures every test module shares. Plain helpers are in tests/helpers.py."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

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
def no_real_logins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the On-call agent away from the developer's own Desk logins."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("ONCALL_DESK_TOKEN", raising=False)
