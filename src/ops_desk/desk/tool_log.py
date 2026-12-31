"""One log line and one span for each tool call: its name, how it ended and how long it took."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from ops_desk.desk.request_trace import tool_call_span
from ops_desk.logs import get_logger

_log = get_logger(__name__)


@contextmanager
def logged_tool_call(tool: str | None, meta: Mapping[str, Any] | None = None) -> Generator[None]:
    """Log and trace the call made inside. `tool` is None if the Desk has no such tool.

    The arguments and the result are in neither. Both can hold any text the caller
    likes, and the On-call agent's record of the Investigation has them. `meta` is the
    message's `_meta`, which may say what trace the call belongs to.
    """
    # The caller chose the name, so an unknown one isn't repeated.
    name = tool or "(unknown)"
    started = time.monotonic()
    level, outcome, error_type = logging.INFO, "ok", None
    with tool_call_span(name, meta) as span:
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
            span.set("ops_desk.outcome", outcome)
            span.set("error.type", error_type)
            if outcome == "crash":
                # The other outcomes aren't the Desk's failure.
                span.fail(error_type or outcome)
            _log.log(
                level,
                "tool call",
                tool=name,
                outcome=outcome,
                seconds=round(time.monotonic() - started, 4),
                **({"error_type": error_type} if error_type else {}),
            )


def _without_wrappers(error: BaseException) -> BaseException:
    """What the tool raised. The Desk and the SDK each wrap that in a `ToolError`."""
    while isinstance(error, ToolError) and error.__cause__ is not None:
        error = error.__cause__
    return error
