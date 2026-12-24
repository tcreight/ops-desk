"""The Desk's web app: FastAPI with the MCP server's endpoint at `/mcp`."""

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
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True, json_response=True
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        # Starlette never runs a mounted app's lifespan, so the outer app has
        # to start the SDK's session manager itself.
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(title="ops-desk", lifespan=lifespan)

    # Register the Desk's own HTTP routes here, ABOVE the mount: the mount
    # below catches every path no earlier route matched.
    #
    # The whole SDK app is mounted at the root, not at MCP_PATH. Mounting at
    # MCP_PATH makes `POST /mcp` answer 307 to `/mcp/`, which breaks clients
    # that don't follow a redirect on POST. Mounting the SDK app intact (rather
    # than copying its routes) also keeps its middleware and the OAuth metadata
    # routes it adds at the root once auth arrives (#10).
    app.mount("/", mcp_app)
    return app
