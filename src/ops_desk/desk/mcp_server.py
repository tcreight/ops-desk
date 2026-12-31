"""The Desk's MCP tools, built over a Lab backend.

Every tool is read-only (ADR-0002), and its annotations say so, so any MCP
client can see that calling it never changes the Lab.
"""

from __future__ import annotations

from typing import Annotated

from mcp.server.auth import settings as sdk_auth
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from ops_desk.desk.access_tokens import AuthKitTokenVerifier
from ops_desk.desk.auth import INVESTIGATIONS_WRITE, LAB_READ, AuthSettings
from ops_desk.desk.history_tools import add_history_tools
from ops_desk.desk.strict_server import StrictMCPServer
from ops_desk.desk.tool_errors import lab_errors_reach_the_client
from ops_desk.lab.backend import LabBackend
from ops_desk.lab.models import Container, GpuStatus, Host

# Shared by every Desk tool. `open_world_hint=False`: the tools see only the
# Lab, never the wider internet.
READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def build_mcp_server(
    lab: LabBackend,
    auth: AuthSettings | None,
    resource: str,
    verifier: AuthKitTokenVerifier | None,
    *,
    stores_investigations: bool,
) -> MCPServer:
    """Build the Desk's MCP server, with every tool reading from `lab`.

    With `auth`, every request to it needs a token with `lab:read`, issued for
    `resource` and accepted by `verifier`. If the Desk `stores_investigations`,
    clients are also told about the scope for that. No tool ever uses it.
    """
    server = StrictMCPServer(
        name="ops-desk",
        instructions="Read-only tools for investigating Incidents in a Lab.",
        auth=_sdk_auth_settings(auth, resource, stores_investigations) if auth else None,
        token_verifier=verifier,
        # Leaves logging alone, instead of adding a plain-text handler.
        log_level=None,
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
        with lab_errors_reach_the_client():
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
        with lab_errors_reach_the_client():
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
        with lab_errors_reach_the_client():
            return list(lab.get_gpu_status(host))

    add_history_tools(server, lab, READ_ONLY)
    return server


def _sdk_auth_settings(
    auth: AuthSettings, resource: str, stores_investigations: bool
) -> sdk_auth.AuthSettings:
    # From plain strings: `AnyHttpUrl(...)` would add a slash to the issuer,
    # and clients compare issuers exactly.
    return sdk_auth.AuthSettings.model_validate(
        {
            "issuer_url": auth.issuer,
            "resource_server_url": resource,
            # Checked on the endpoint, before any MCP message is read. That is
            # the only place that can still answer with an HTTP 403, and it
            # covers every tool, including the next one somebody adds.
            "required_scopes": [LAB_READ],
            # Clients ask for everything listed here, and AuthKit fails a login
            # that asks for a scope that isn't one of its defaults. So the
            # second one is listed only once there is a use for it.
            "scopes_supported": [LAB_READ, INVESTIGATIONS_WRITE]
            if stores_investigations
            else [LAB_READ],
            "validate_token_resource": True,
        }
    )
