"""Helpers several test modules share."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from mcp.types import CallToolResult, TextContent

from ops_desk.desk.app import create_app
from ops_desk.desk.auth import INVESTIGATIONS_WRITE, LAB_READ, AuthSettings
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.lab.scenario import SCENARIOS
from ops_desk.lab.simulated import SimulatedLab
from tests.fake_issuer import FakeIssuer, running_issuer
from tests.serving import free_port, serving

# Every packaged Scenario, sorted so parametrized tests run in a stable order.
SCENARIO_FILES = sorted(
    (entry for entry in SCENARIOS.iterdir() if entry.name.endswith(".yaml")),
    key=lambda entry: entry.name,
)


@asynccontextmanager
async def running_desk(
    lab: SimulatedLab, *, store: InvestigationStore | None = None
) -> AsyncGenerator[str]:
    """Run the Desk over `lab` on a free local port and yield its MCP endpoint."""
    port = free_port()
    async with serving(create_app(lab, store=store), port):
        yield f"http://127.0.0.1:{port}/mcp"


@asynccontextmanager
async def running_desk_with_auth(
    lab: SimulatedLab, *allowed_users: str, store: InvestigationStore | None = None
) -> AsyncGenerator[tuple[str, FakeIssuer]]:
    """The same with auth on. Yields the endpoint and the issuer it trusts."""
    port = free_port()
    public_url = f"http://127.0.0.1:{port}"
    async with running_issuer(f"{public_url}/mcp") as issuer:
        auth = AuthSettings(
            issuer=issuer.url,
            public_url=public_url,
            allowed_users=frozenset(allowed_users or ["user_allowed"]),
        )
        if store is not None:
            # What the README has the maintainer do in AuthKit.
            issuer.default_scopes = [LAB_READ, INVESTIGATIONS_WRITE]
        async with serving(create_app(lab, auth=auth, store=store), port):
            yield issuer.resource, issuer


def error_text(result: CallToolResult) -> str:
    """The message the client received from a call that had to fail."""
    assert result.is_error is True
    assert result.structured_content is None
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text


def log_lines(output: str) -> list[dict[str, Any]]:
    """Every line of `output`, each of which must be one JSON object."""
    lines = [json.loads(line) for line in output.splitlines()]
    assert all(isinstance(line, dict) for line in lines)
    return lines


def leaked_parts(output: str, secret: str, size: int = 12) -> list[str]:
    """Every run of `size` characters of `secret` that shows up in `output`."""
    assert len(secret) >= size
    parts = (secret[start : start + size] for start in range(len(secret) - size + 1))
    return [part for part in parts if part in output]
