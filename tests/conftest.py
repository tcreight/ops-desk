"""Fixtures every test module shares. Plain helpers are in tests/helpers.py."""

from __future__ import annotations

from pathlib import Path

import pytest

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
    monkeypatch.delenv("ONCALL_DESK_TOKEN", raising=False)
