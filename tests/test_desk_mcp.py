"""Integration: a real MCP client talks to a running Desk over streamable HTTP.

The Desk runs on a real uvicorn server on a free local port, so these tests
cover the FastAPI mount, the lifespan wiring and the transport. An in-process
client would pass even if the mount were broken.
"""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator
from typing import Any

import anyio
import pytest
import uvicorn
from mcp import Client

from ops_desk.desk.app import create_app
from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.simulated import SimulatedLab

pytestmark = pytest.mark.anyio

STARTUP_TIMEOUT_SECONDS = 10


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    """Start the Desk on the Base rack and yield its MCP endpoint."""
    port = _free_port()
    config = uvicorn.Config(
        create_app(SimulatedLab(BASE_RACK)), host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(server.serve)
        # Wait on the server's own flag rather than a fixed sleep.
        with anyio.fail_after(STARTUP_TIMEOUT_SECONDS):
            while not server.started:
                await anyio.sleep(0.02)
        yield f"http://127.0.0.1:{port}/mcp"
        server.should_exit = True


def _expected_hosts() -> list[dict[str, Any]]:
    return [host.model_dump(mode="json") for host in BASE_RACK.hosts]


async def test_the_desk_serves_exactly_list_hosts(desk_url: str) -> None:
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    assert [tool.name for tool in tools] == ["list_hosts"]


async def test_list_hosts_is_annotated_read_only(desk_url: str) -> None:
    # ADR-0002: clients can see that the tool never changes the Lab.
    async with Client(desk_url) as client:
        (tool,) = (await client.list_tools()).tools
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True


async def test_list_hosts_returns_the_base_racks_hosts(desk_url: str) -> None:
    async with Client(desk_url) as client:
        result = await client.call_tool("list_hosts", {})
    assert result.is_error is False
    assert result.structured_content == {"result": _expected_hosts()}


async def test_list_hosts_gives_the_same_answer_every_time(desk_url: str) -> None:
    # ADR-0002 and ADR-0003: no side effects, and a frozen Lab.
    async with Client(desk_url) as client:
        first = await client.call_tool("list_hosts", {})
        second = await client.call_tool("list_hosts", {})
    assert first.structured_content == second.structured_content
