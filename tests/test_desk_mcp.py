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
from ops_desk.lab.models import Host
from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, load_scenario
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
    assert sorted(tool.name for tool in tools) == [
        "get_container",
        "get_gpu_status",
        "get_host",
        "get_incident",
        "get_metric_series",
        "list_containers",
        "list_hosts",
        "search_logs",
    ]


async def test_every_tool_is_annotated_read_only(desk_url: str) -> None:
    # ADR-0002: clients can see that no tool ever changes the Lab.
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    assert tools
    for tool in tools:
        assert tool.annotations is not None, tool.name
        assert tool.annotations.read_only_hint is True, tool.name
        assert tool.annotations.destructive_hint is False, tool.name
        assert tool.annotations.idempotent_hint is True, tool.name


async def test_every_tool_and_argument_is_described(desk_url: str) -> None:
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        assert tool.description, tool.name
        for argument, schema in tool.input_schema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{argument}"


async def test_no_tool_mentions_faults(desk_url: str) -> None:
    # A Fault is hidden from the On-call agent (GLOSSARY.md). Model docstrings
    # end up in output schemas, so a design note there would reach the agent.
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    for tool in tools:
        assert "fault" not in tool.model_dump_json().lower().replace("default", ""), tool.name


@pytest.mark.parametrize(
    ("tool_name", "argument"),
    [("get_host", "name"), ("get_container", "name"), ("get_gpu_status", "host")],
)
async def test_a_lookup_tool_takes_one_required_string(
    desk_url: str, tool_name: str, argument: str
) -> None:
    async with Client(desk_url) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = tools[tool_name].input_schema
    assert list(schema["properties"]) == [argument]
    assert schema["properties"][argument]["type"] == "string"
    assert schema["required"] == [argument]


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


# --- The other tools --------------------------------------------------------


async def test_get_host_returns_one_host(desk_url: str) -> None:
    async with Client(desk_url) as client:
        result = await client.call_tool("get_host", {"name": "nas-1"})
    assert result.is_error is False
    assert result.structured_content == {
        "name": "nas-1",
        "fqdn": "nas-1.base.example",
        "role": "nas",
        "address": "198.51.100.21",
        "cpu_cores": 4,
        "memory_gib": 32,
    }


async def test_list_containers_returns_the_base_racks_containers(desk_url: str) -> None:
    async with Client(desk_url) as client:
        result = await client.call_tool("list_containers", {})
    assert result.is_error is False
    assert result.structured_content == {
        "result": [container.model_dump(mode="json") for container in BASE_RACK.containers]
    }


async def test_get_container_returns_one_container(desk_url: str) -> None:
    async with Client(desk_url) as client:
        result = await client.call_tool("get_container", {"name": "llm"})
    assert result.is_error is False
    assert result.structured_content == {"name": "llm", "host": "gpu-1", "service": "ollama"}


async def test_get_gpu_status_returns_the_hosts_gpus(desk_url: str) -> None:
    async with Client(desk_url) as client:
        result = await client.call_tool("get_gpu_status", {"host": "gpu-1"})
    assert result.is_error is False
    assert result.structured_content == {
        "result": [
            {
                "host": "gpu-1",
                "index": 0,
                "model": "Example Compute 48",
                "memory_gib": 48,
                "max_clock_mhz": 2600,
                "throttle_temperature_c": 90,
                "temperature_c": 64,
                "clock_mhz": 2550,
                "utilization_percent": 55,
                "memory_used_gib": 21,
            }
        ]
    }


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("get_host", {"name": "gpu-1"}),
        ("list_containers", {}),
        ("get_container", {"name": "llm"}),
        ("get_gpu_status", {"host": "gpu-1"}),
    ],
)
async def test_a_tool_gives_the_same_answer_every_time(
    desk_url: str, tool_name: str, arguments: dict[str, str]
) -> None:
    # ADR-0002 and ADR-0003: no side effects, and a frozen Lab.
    async with Client(desk_url) as client:
        first = await client.call_tool(tool_name, arguments)
        second = await client.call_tool(tool_name, arguments)
    assert first.is_error is False
    assert first.content == second.content
    assert first.structured_content == second.structured_content


# --- Failing loudly (ADR-0006) ----------------------------------------------


async def _error_text(url: str, tool_name: str, arguments: dict[str, str]) -> str:
    """Call a tool that must fail; return the message the client received."""
    async with Client(url) as client:
        result = await client.call_tool(tool_name, arguments)
    assert result.is_error is True
    assert result.structured_content is None
    (content,) = result.content
    assert content.type == "text"
    return content.text


@pytest.mark.parametrize(
    ("tool_name", "arguments", "problem", "modeled"),
    [
        ("get_host", {"name": "pve-9"}, "host 'pve-9' is not modeled", "gpu-1, nas-1, pve-1"),
        ("get_container", {"name": "wiki"}, "container 'wiki' is not modeled", "alerts, auth"),
        ("get_gpu_status", {"host": "pve-9"}, "host 'pve-9' is not modeled", "gpu-1, nas-1"),
        # A modeled host with no GPU: a different mistake, so a different message.
        ("get_gpu_status", {"host": "nas-1"}, "no GPU is modeled on host 'nas-1'", "gpu-1"),
    ],
)
async def test_asking_for_something_unknown_is_a_clear_tool_error(
    desk_url: str, tool_name: str, arguments: dict[str, str], problem: str, modeled: str
) -> None:
    # The message must reach the client: the SDK hides the text of any
    # exception that isn't a ToolError.
    message = await _error_text(desk_url, tool_name, arguments)
    assert problem in message
    # The names that would have worked, so the caller can correct itself.
    assert modeled in message


async def test_a_removed_hosts_gpu_and_containers_are_unknown() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "reshaped-rack.yaml"))
    async with running_desk(lab) as url:
        assert "host 'gpu-1' is not modeled" in await _error_text(
            url, "get_gpu_status", {"host": "gpu-1"}
        )
        assert "container 'llm' is not modeled" in await _error_text(
            url, "get_container", {"name": "llm"}
        )
        # No GPU anywhere in this Scenario: the message says so.
        assert "hosts with a GPU: none" in await _error_text(
            url, "get_gpu_status", {"host": "pve-1"}
        )


async def test_every_tool_refuses_an_undeclared_argument(desk_url: str) -> None:
    # The SDK would drop it, and the caller would think a filter had worked.
    # Every tool is covered by listing them, so a new tool can't be missed.
    async with Client(desk_url) as client:
        tools = (await client.list_tools()).tools
    assert tools
    for tool in tools:
        assert tool.input_schema["additionalProperties"] is False, tool.name
        message = await _error_text(desk_url, tool.name, {"no_such_argument": "x"})
        assert f"{tool.name} has no argument 'no_such_argument'" in message


async def test_an_undeclared_argument_is_refused_beside_a_valid_one(desk_url: str) -> None:
    message = await _error_text(desk_url, "get_container", {"name": "llm", "host": "nas-1"})
    assert message.endswith("get_container has no argument 'host'; its arguments: name")


async def test_an_unexpected_error_keeps_its_text_from_the_client() -> None:
    # Only the Lab's own lookup errors are meant for the client. A crash could
    # carry internal details.
    class CrashingLab(SimulatedLab):
        def get_host(self, name: str) -> Host:
            raise RuntimeError("internal detail")

    async with running_desk(CrashingLab(load_scenario(BASE_SCENARIO))) as url:
        message = await _error_text(url, "get_host", {"name": "pve-1"})
    assert "internal detail" not in message
