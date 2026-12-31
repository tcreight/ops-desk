"""Helpers several test modules share."""

from __future__ import annotations

import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio
import uvicorn
from mcp.types import CallToolResult, TextContent

from ops_desk.desk.app import create_app
from ops_desk.lab.scenario import SCENARIOS
from ops_desk.lab.simulated import SimulatedLab

STARTUP_TIMEOUT_SECONDS = 10

# Every packaged Scenario, sorted so parametrized tests run in a stable order.
SCENARIO_FILES = sorted(
    (entry for entry in SCENARIOS.iterdir() if entry.name.endswith(".yaml")),
    key=lambda entry: entry.name,
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@asynccontextmanager
async def running_desk(lab: SimulatedLab) -> AsyncGenerator[str]:
    """Run the Desk over `lab` on a free local port and yield its MCP endpoint."""
    port = _free_port()
    config = uvicorn.Config(create_app(lab), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(server.serve)
        # Wait on the server's own flag rather than a fixed sleep.
        with anyio.fail_after(STARTUP_TIMEOUT_SECONDS):
            while not server.started:
                await anyio.sleep(0.02)
        yield f"http://127.0.0.1:{port}/mcp"
        server.should_exit = True


def error_text(result: CallToolResult) -> str:
    """The message the client received from a call that had to fail."""
    assert result.is_error is True
    assert result.structured_content is None
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text
