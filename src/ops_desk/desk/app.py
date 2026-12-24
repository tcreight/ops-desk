"""The Desk's web app: FastAPI with the MCP server mounted at `/mcp`."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ops_desk.desk.mcp_server import build_mcp_server
from ops_desk.lab.backend import LabBackend

MCP_PATH = "/mcp"


def create_app(lab: LabBackend) -> FastAPI:
    """Build the Desk over `lab`. The Desk reaches the Lab only through it (ADR-0001)."""
    mcp_server = build_mcp_server(lab)
    # Stateless JSON: the Desk never pushes messages to a client, and every
    # call is a pure read of a frozen Lab (ADR-0003). With no session state,
    # any Desk instance can answer any request.
    #
    # The SDK app serves the MCP endpoint at its own root, and FastAPI mounts
    # it at MCP_PATH. A mounted app's routes see the path below the mount.
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/", stateless_http=True, json_response=True
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        # Starlette never runs a mounted app's lifespan, so the outer app has
        # to start the SDK's session manager itself.
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="ops-desk", lifespan=lifespan)
    app.mount(MCP_PATH, mcp_app)
    return app
