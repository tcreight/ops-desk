"""How a request to the Desk joins the caller's trace.

A caller says which span its request belongs to in up to two places. MCP's own is
`_meta.traceparent` in the message (SEP-414), one for each tool call. The other is
the HTTP header `traceparent`, for the request as a whole. The On-call agent sends
the same span in both.

- **A tool call's span** has the parent in `_meta`, as OpenTelemetry's conventions
  for MCP say. Without one there, it has the header's. It never has two.
- **The request's log lines** have the header's trace ID, because they are about more
  than one message, or about a request refused before any message was read. Without
  a header, the Desk makes an ID up, and a tool call without a parent uses that too.

Both come from the caller, so anybody can send anything: see
`tracing.read_traceparent`. And only a tool call gets a span, which with auth on
means that the caller's token was accepted. A stranger can't cause a single one.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from opentelemetry.trace import SpanContext, SpanKind, format_trace_id
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from ops_desk import logs, tracing

_HEADER = "traceparent"


@dataclass(frozen=True)
class _RequestTrace:
    trace_id: str
    # None if the ID was made up here.
    parent: SpanContext | None


_request: ContextVar[_RequestTrace | None] = ContextVar("request_trace", default=None)


class TraceRequests:
    """ASGI middleware that puts the trace ID on a request's log lines. Goes outermost."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = _trace_of(Headers(scope=scope)) if scope["type"] == "http" else None
        if request is None:
            await self._app(scope, receive, send)
            return
        token = _request.set(request)
        try:
            # uvicorn logs a crash after the exception has left the app, and has
            # started a task for this request alone.
            with logs.use_trace_id(request.trace_id, and_after_a_crash=True):
                await self._app(scope, receive, send)
        finally:
            _request.reset(token)


def _trace_of(headers: Headers) -> _RequestTrace | None:
    sent = headers.getlist(_HEADER)
    # More than one is as good as none: there's no telling which is meant.
    if len(sent) == 1 and (parent := tracing.read_traceparent(sent[0])):
        return _RequestTrace(format_trace_id(parent.trace_id), parent)
    return _RequestTrace(tracing.new_trace_id(), None) if tracing.is_on() else None


@contextmanager
def tool_call_span(tool: str, meta: Mapping[str, Any] | None) -> Generator[tracing.Span]:
    """The span of one tool call. `meta` is the message's `_meta`.

    `tool` must be the name of a tool the Desk has, or fixed text.
    """
    request = _request.get()
    parent = tracing.read_traceparent((meta or {}).get(_HEADER)) or (request and request.parent)
    with tracing.span(
        f"tools/call {tool}",
        SpanKind.SERVER,
        parent=parent,
        # Never the current span, which the MCP SDK takes from the caller unchecked.
        trace_id=request.trace_id if request else tracing.new_trace_id(),
    ) as span:
        span.set("mcp.method.name", "tools/call")
        span.set("gen_ai.operation.name", "execute_tool")
        span.set("gen_ai.tool.name", tool)
        yield span
