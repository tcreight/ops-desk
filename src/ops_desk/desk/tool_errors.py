"""How the Lab's errors reach an MCP client."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from mcp.server.mcpserver.exceptions import ToolError

from ops_desk.lab.errors import InvalidWindowError, NotModeledError


@contextmanager
def lab_errors_reach_the_client() -> Generator[None]:
    """Re-raise the Lab's own errors as `ToolError`.

    The MCP SDK passes only a `ToolError`'s message to the client. Any other
    exception counts as a crash and arrives as a bare "Error executing tool".
    """
    try:
        yield
    except (NotModeledError, InvalidWindowError) as error:
        raise ToolError(str(error)) from error
