"""The Desk's MCP tools, built over a Lab backend.

Every tool is read-only (ADR-0002), and its annotations say so, so any MCP
client can see that calling it never changes the Lab.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from ops_desk.desk.history_tools import add_history_tools
from ops_desk.desk.strict_server import StrictMCPServer
from ops_desk.lab.backend import LabBackend
from ops_desk.lab.errors import NotModeledError
from ops_desk.lab.models import Container, GpuStatus, Host

# Shared by every Desk tool. `open_world_hint=False`: the tools see only the
# Lab, never the wider internet.
READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


@contextmanager
def _lookup_errors_reach_the_client() -> Generator[None]:
    """Turn the Lab's `NotModeledError` into a `ToolError`.

    The SDK sends a client the text of a `ToolError` only. Any other exception
    counts as a crash, and the client sees just "Error executing tool <name>".
    """
    try:
        yield
    except NotModeledError as error:
        raise ToolError(str(error)) from error


def build_mcp_server(lab: LabBackend) -> MCPServer:
    """Build the Desk's MCP server, with every tool reading from `lab`."""
    server = StrictMCPServer(
        name="ops-desk",
        instructions="Read-only tools for investigating Incidents in a Lab.",
    )

    @server.tool(annotations=READ_ONLY)
    def list_hosts() -> list[Host]:
        """List every host in the Lab: its name, role, address, CPU cores and memory."""
        return list(lab.list_hosts())

    @server.tool(annotations=READ_ONLY)
    def get_host(
        name: Annotated[str, Field(description="The host's name, as list_hosts gives it.")],
    ) -> Host:
        """Get one host by name: its role, address, CPU cores and memory.

        A name that isn't in the Lab is an error.
        """
        with _lookup_errors_reach_the_client():
            return lab.get_host(name)

    @server.tool(annotations=READ_ONLY)
    def list_containers() -> list[Container]:
        """List every container in the Lab: its name, the host it runs on and its service."""
        return list(lab.list_containers())

    @server.tool(annotations=READ_ONLY)
    def get_container(
        name: Annotated[
            str, Field(description="The container's name, as list_containers gives it.")
        ],
    ) -> Container:
        """Get one container by name: the host it runs on and its service.

        A name that isn't in the Lab is an error.
        """
        with _lookup_errors_reach_the_client():
            return lab.get_container(name)

    @server.tool(annotations=READ_ONLY)
    def get_gpu_status(
        host: Annotated[str, Field(description="The name of the host the GPUs are in.")],
    ) -> list[GpuStatus]:
        """Get the current status of every GPU in one host.

        Each GPU has its temperature, clock speed, utilization and memory use,
        with its maximum clock speed, throttle temperature and total memory to
        compare them with. A host that isn't in the Lab, or that has no GPU, is
        an error.
        """
        with _lookup_errors_reach_the_client():
            return list(lab.get_gpu_status(host))

    add_history_tools(server, lab, READ_ONLY)
    return server
