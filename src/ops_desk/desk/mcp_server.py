"""The Desk's MCP tools, built over a Lab backend.

Every tool is read-only (ADR-0002), and its annotations say so, so any MCP
client can see that calling it never changes the Lab.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from ops_desk.desk.history_tools import add_history_tools
from ops_desk.lab.backend import LabBackend
from ops_desk.lab.models import Host

# Shared by every Desk tool. `open_world_hint=False`: the tools see only the
# Lab, never the wider internet.
READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def build_mcp_server(lab: LabBackend) -> MCPServer:
    """Build the Desk's MCP server, with every tool reading from `lab`."""
    server = MCPServer(
        name="ops-desk",
        instructions="Read-only tools for investigating Incidents in a Lab.",
    )

    @server.tool(annotations=READ_ONLY)
    def list_hosts() -> list[Host]:
        """List every host in the Lab: its name, role, address, CPU cores and memory."""
        return list(lab.list_hosts())

    add_history_tools(server, lab, READ_ONLY)
    return server
