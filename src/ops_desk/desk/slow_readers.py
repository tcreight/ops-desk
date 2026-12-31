"""Close the connection of a client that is too slow to take its answer.

An answer that a client doesn't take waits in this machine's memory, which is 256 MB for
everything. uvicorn waits for such a client for ever, and an ASGI app can't end its
connection: what was already written stays until the client takes it. So this is done
where the connection is.
"""

from __future__ import annotations

import asyncio
import socket
from typing import Any

from uvicorn.protocols.http.h11_impl import H11Protocol

# To take all of a piece, which is what an app gave to one `send`. The replay pages send
# 16 kB at a time. A tool's answer is one piece, however long it is.
STUCK_SECONDS = 20
# How much the operating system may hold for one connection. Linux doubles it. By default
# it can grow to 4 MB each, which counts towards the 256 MB too.
_SYSTEM_BUFFER_BYTES = 32 * 1024


class DropsSlowReaders(H11Protocol):
    """uvicorn's own protocol, with a limit on how long a client may take over each piece."""

    _drop: asyncio.TimerHandle | None = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        # Pause as soon as anything has to wait, so that `STUCK_SECONDS` covers all of it.
        transport.set_write_buffer_limits(high=0)
        connection: Any = transport.get_extra_info("socket")
        if connection is not None:
            connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _SYSTEM_BUFFER_BYTES)
        super().connection_made(transport)

    def pause_writing(self) -> None:
        super().pause_writing()
        # `close` would go on waiting for the client. `abort` drops what it hasn't taken.
        self._drop = asyncio.get_running_loop().call_later(STUCK_SECONDS, self.transport.abort)

    def resume_writing(self) -> None:
        self._stop_the_clock()
        super().resume_writing()

    def connection_lost(self, exc: Exception | None) -> None:
        self._stop_the_clock()
        super().connection_lost(exc)

    def _stop_the_clock(self) -> None:
        if self._drop is not None:
            self._drop.cancel()
            self._drop = None
