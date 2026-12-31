"""Integration: a real MCP client talks to a running Desk over streamable HTTP.

The Desk runs on a real uvicorn server on a free local port, so these tests
cover the FastAPI mount, the lifespan wiring and the transport. An in-process
client would pass even if the mount were broken.
"""

from __future__ import annotations

import http.client
import json
import socket
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest
import uvicorn
from mcp import Client

from ops_desk.desk.app import create_app
from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.scenario import BASE_SCENARIO, load_scenario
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


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    """The Desk on the packaged base Scenario."""
    async with running_desk(SimulatedLab(load_scenario(BASE_SCENARIO))) as url:
        yield url


def _expected_hosts() -> list[dict[str, Any]]:
    return [host.model_dump(mode="json") for host in BASE_RACK.hosts]


def _post_status(url: str, path: str) -> int:
    """POST a tools/list request with no redirect following; return the status."""
    host, port = url.removeprefix("http://").split("/")[0].split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=5)
    try:
        connection.request(
            "POST",
            path,
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        return connection.getresponse().status
    finally:
        connection.close()


async def test_the_endpoint_answers_at_mcp_without_a_redirect(desk_url: str) -> None:
    # Not every MCP client follows a redirect on POST, and behind a TLS proxy
    # a redirect can point at plain http. The documented URL must answer itself.
    status = await anyio.to_thread.run_sync(_post_status, desk_url, "/mcp")
    assert status == 200


async def test_the_desk_serves_exactly_these_tools(desk_url: str) -> None:
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    assert [tool.name for tool in tools] == [
        "list_hosts",
        "get_metric_series",
        "search_logs",
        "get_incident",
    ]


async def test_every_tool_is_annotated_read_only(desk_url: str) -> None:
    # ADR-0002: clients can see that no tool ever changes the Lab.
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        assert tool.annotations is not None, tool.name
        assert tool.annotations.read_only_hint is True, tool.name
        assert tool.annotations.destructive_hint is False, tool.name
        assert tool.annotations.idempotent_hint is True, tool.name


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


async def test_list_hosts_reflects_the_scenario_the_desk_started_on(tmp_path: Path) -> None:
    path = tmp_path / "changed.yaml"
    path.write_text(
        """\
name: changed
seed: 1
lab_clock: 2026-12-01T03:00:00Z
hosts:
  remove: [gpu-1]
  add:
    - {name: pve-4, role: proxmox-node, address: 198.51.100.14, cpu_cores: 8, memory_gib: 64}
containers:
  remove: [llm, notebooks]
"""
    )
    async with running_desk(SimulatedLab(load_scenario(path))) as url, Client(url) as client:
        result = await client.call_tool("list_hosts", {})
    assert result.structured_content is not None
    names = [host["name"] for host in result.structured_content["result"]]
    assert names == ["pve-1", "pve-2", "pve-3", "nas-1", "pve-4"]
