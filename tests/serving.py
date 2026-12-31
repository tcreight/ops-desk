"""Run a web app on a local port for the length of a test."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

import anyio
import uvicorn
from starlette.types import ASGIApp

STARTUP_TIMEOUT_SECONDS = 10


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@asynccontextmanager
async def serving(
    app: ASGIApp, port: int, http: type[asyncio.Protocol] | Literal["auto"] = "auto"
) -> AsyncGenerator[None]:
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, http=http, log_level="warning", log_config=None
    )
    server = uvicorn.Server(config)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(server.serve)
        # Wait on the server's own flag rather than a fixed sleep.
        with anyio.fail_after(STARTUP_TIMEOUT_SECONDS):
            while not server.started:
                await anyio.sleep(0.02)
        yield
        server.should_exit = True
