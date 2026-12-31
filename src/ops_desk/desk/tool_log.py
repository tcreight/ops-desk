"""One log line for each tool call: its name, how it ended and how long it took."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager

from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from ops_desk.logs import get_logger

_log = get_logger(__name__)


@contextmanager
def logged_tool_call(tool: str | None) -> Generator[None]:
    """Log the call made inside. `tool` is None if the Desk has no such tool.

    The arguments and the result aren't logged. Both can hold any text the caller
    likes, and the On-call agent's record of the Investigation has them.
    """
    started = time.monotonic()
    level, outcome, error_type = logging.INFO, "ok", None
    try:
        yield
    except BaseException as error:
        error_type = type(_without_wrappers(error)).__name__
        if isinstance(error, UnexpectedToolError):
            level, outcome = logging.ERROR, "crash"
        elif isinstance(error, ToolError):
            # The caller asked for something there isn't, and was told so.
            outcome = "caller_error"
        elif isinstance(error, Exception):
            level, outcome = logging.ERROR, "crash"
        else:
            # The caller left, or the Desk is stopping.
            outcome = "cancelled"
        raise
    finally:
        _log.log(
            level,
            "tool call",
            # The caller chose the name, so an unknown one isn't repeated.
            tool=tool or "(unknown)",
            outcome=outcome,
            seconds=round(time.monotonic() - started, 4),
            **({"error_type": error_type} if error_type else {}),
        )


def _without_wrappers(error: BaseException) -> BaseException:
    """What the tool raised. The Desk and the SDK each wrap that in a `ToolError`."""
    while isinstance(error, ToolError) and error.__cause__ is not None:
        error = error.__cause__
    return error
