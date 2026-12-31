"""Fixtures every test module shares. Plain helpers are in tests/helpers.py."""

from __future__ import annotations

import pytest

# Before anything imports it, so a failed assert in a helper explains itself too.
pytest.register_assert_rewrite("tests.helpers")


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only, the loop uvicorn serves the Desk on."""
    return "asyncio"
