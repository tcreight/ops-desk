"""OpenTelemetry tracing for both commands, sent over OTLP to whatever backend is set.

Both the Desk and the On-call agent use this module, so it must never import
either of them, or the Lab (ADR-0004).

It is off unless an OTLP endpoint is set. Then no span is made, nothing is sent and
the SDK isn't even imported.

What keeps secrets out is the same as in `logs.py`: a span is built only from parts
known to be safe.

- Every span is made here, by hand. The tracer provider is private to this module.
  The MCP and Anthropic SDKs make spans too, but only with a global provider, and
  theirs can hold exception text and names that the caller chose.
- A span has a fixed kind of name and the attributes in `Attribute`. It has no
  events and no status description, which is where exceptions would go.
- The resource says which command this is. It isn't read from the environment.
"""

from __future__ import annotations

import os
import re
import secrets
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Literal, get_args

# Only the API, which the MCP SDK imports anyway. The SDK is imported when it's needed.
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import NonRecordingSpan, SpanContext, SpanKind, StatusCode, TraceFlags

from ops_desk import logs

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

_log = logs.get_logger(__name__)

# Everything a span may say. Before adding one, make sure that no caller, model or
# library can put a secret or somebody's text in it. The names that aren't ours come
# from OpenTelemetry's conventions for generative AI and MCP
# (https://github.com/open-telemetry/semantic-conventions-genai, read 2026-12-31).
# They are still marked as in development, so a name may change there.
type Attribute = Literal[
    "error.type",
    "gen_ai.agent.name",
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.request.model",
    "gen_ai.tool.name",
    # Every kind of input token. The two below are part of it.
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cache_write.input_tokens",
    "gen_ai.usage.output_tokens",
    "mcp.method.name",
    # Ours, where there is no convention.
    "ops_desk.cost_usd",
    "ops_desk.incident.id",
    "ops_desk.outcome",
    "ops_desk.tool_calls",
]
ATTRIBUTES: frozenset[str] = frozenset(get_args(Attribute.__value__))

# How long a command may take to send its last spans when it stops. For the Desk this
# comes after SHUTDOWN_TIMEOUT_SECONDS, and both must fit in kill_timeout in fly.toml.
FLUSH_TIMEOUT_SECONDS = 3
_LONGEST_VALUE = 200
_NO_ENDPOINT = ""

# Only version 00, the only one there is. A later one would be ignored, not misread.
_TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")


@dataclass(frozen=True)
class _Tracing:
    provider: TracerProvider
    tracer: trace.Tracer


_tracing: _Tracing | None = None
# The trace ID for the next span without a parent, if it has been chosen already.
_chosen_trace_id: ContextVar[str | None] = ContextVar("chosen_trace_id", default=None)


# --- Turning it on and off ----------------------------------------------------------------


def endpoint_from(environment: Mapping[str, str]) -> str:
    """Where to send spans, or an empty string for nowhere.

    From OpenTelemetry's own variables: the endpoint for traces, or else the one for
    everything, to which the path is added.
    """
    if environment.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        return _NO_ENDPOINT
    if environment.get("OTEL_TRACES_EXPORTER", "").strip().lower() == "none":
        return _NO_ENDPOINT
    if for_traces := environment.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip():
        return for_traces
    for_everything = environment.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    return f"{for_everything.rstrip('/')}/v1/traces" if for_everything else _NO_ENDPOINT


def configure(process: str, *, scenario: str | None = None) -> None:
    """Start tracing if an endpoint is set. Call it once, after `logs.configure`.

    `scenario` goes on every span. Only the Desk knows it, and the name can give away
    the Fault. Settings that make no sense leave tracing off, with a warning: they are
    no reason to stop the command.
    """
    endpoint = endpoint_from(os.environ)
    if not endpoint:
        return
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # The exporter reads the headers from OTEL_EXPORTER_OTLP_HEADERS itself.
        # A batch is sent from a thread, so a slow backend never holds up the work.
        # When the queue is full, spans are dropped.
        start(process, BatchSpanProcessor(OTLPSpanExporter(endpoint)), scenario=scenario)
    except Exception as error:
        _log.warning("tracing not started", error_type=type(error).__name__, exc_info=error)


def start(process: str, processor: SpanProcessor, *, scenario: str | None = None) -> None:
    """Start tracing into `processor`. Tests use it to keep the spans in memory."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    class Ids(RandomIdGenerator):
        def generate_trace_id(self) -> int:
            chosen = _chosen_trace_id.get()
            return int(chosen, 16) if chosen else super().generate_trace_id()

    # Not `Resource.create`, which adds whatever OTEL_RESOURCE_ATTRIBUTES says and
    # can add the command line.
    resource = Resource(
        {
            "service.name": process,
            "service.namespace": "ops-desk",
            "service.version": version("ops-desk"),
            "telemetry.sdk.language": "python",
            "telemetry.sdk.name": "opentelemetry",
            "telemetry.sdk.version": version("opentelemetry-sdk"),
        }
        | ({"ops_desk.scenario": scenario} if scenario else {})
    )
    provider = TracerProvider(
        # Not left to the environment, and above all not to the caller's `sampled`
        # flag. There is one trace for each Investigation, so all of them are kept.
        sampler=ALWAYS_ON,
        resource=resource,
        id_generator=Ids(),
        # `flushed_at_the_end` does it, within a time limit.
        shutdown_on_exit=False,
    )
    provider.add_span_processor(processor)
    global _tracing
    _tracing = _Tracing(provider, provider.get_tracer("ops_desk"))


def is_on() -> bool:
    return _tracing is not None


@contextmanager
def flushed_at_the_end() -> Generator[None]:
    """Send the last spans on the way out, however that happens, and stop tracing."""
    try:
        yield
    finally:
        _stop()


def _stop() -> None:
    global _tracing
    tracing, _tracing = _tracing, None
    if tracing is None:
        return
    # In a thread, because the SDK's own limit is 30 s. As a daemon it can't hold up
    # the exit either. It can still be sending when the process ends.
    sending = threading.Thread(target=tracing.provider.shutdown, daemon=True)
    try:
        sending.start()
        sending.join(FLUSH_TIMEOUT_SECONDS)
    except KeyboardInterrupt:
        # Whoever is waiting has had enough. The command's own work is done, so its
        # exit code stands.
        return
    if sending.is_alive():
        _log.warning("last spans not sent in time")


# --- Spans ----------------------------------------------------------------------------------


class Span:
    """What the rest of the code may do with a span. Does nothing when tracing is off."""

    def __init__(self, span: trace.Span | None) -> None:
        self._span = span

    def set(self, name: Attribute, value: str | int | float | None) -> None:
        """Set an attribute. None, for something that isn't known, leaves it out."""
        # The type checker sees a wrong name first. This is for one it can't see.
        if self._span is None or value is None or name not in ATTRIBUTES:
            return
        self._span.set_attribute(name, value[:_LONGEST_VALUE] if isinstance(value, str) else value)

    def fail(self, error_type: str) -> None:
        """Mark the span as failed. `error_type` is a class name or other fixed text."""
        if self._span is None:
            return
        self.set("error.type", error_type)
        # Without a description, which would be the exception's text.
        self._span.set_status(StatusCode.ERROR)


@contextmanager
def span(
    name: str,
    kind: SpanKind,
    *,
    parent: SpanContext | None = None,
    trace_id: str | None = None,
) -> Generator[Span]:
    """Run the code inside in a span, with its trace ID on every line logged there.

    It is a child of `parent`, or else the start of the trace `trace_id`, or else a
    child of the current span, if there is one. An exception ends the span but isn't
    recorded, so say with `fail` what it was. `name` must be fixed text, apart from a
    tool or model name.
    """
    tracing = _tracing
    if tracing is None:
        yield Span(None)
        return
    context: Context | None = None
    if parent is not None:
        context = trace.set_span_in_context(NonRecordingSpan(parent), Context())
    elif trace_id is not None:
        context = Context()
    chosen = _chosen_trace_id.set(trace_id)
    try:
        started = tracing.tracer.start_span(name[:_LONGEST_VALUE], context, kind)
    finally:
        _chosen_trace_id.reset(chosen)
    with (
        trace.use_span(
            started, end_on_exit=True, record_exception=False, set_status_on_exception=False
        ),
        logs.use_trace_id(trace.format_trace_id(started.get_span_context().trace_id)),
    ):
        yield Span(started)


# --- From one process to the other -------------------------------------------------------


def traceparent() -> str | None:
    """The current span as a W3C `traceparent` header, or None if there is no span."""
    current = trace.get_current_span().get_span_context()
    if _tracing is None or not current.is_valid:
        return None
    trace_id, span_id = (
        trace.format_trace_id(current.trace_id),
        trace.format_span_id(current.span_id),
    )
    return f"00-{trace_id}-{span_id}-{current.trace_flags:02x}"


def read_traceparent(value: object) -> SpanContext | None:
    """Read a `traceparent` that a caller sent, or None if it isn't exactly one.

    The two IDs are all that is used of it: hexadecimal, of a fixed length. Its flag
    can't ask for a trace to be kept. The `tracestate` and `baggage` that may come
    with it are never read, because they hold any text the caller likes, and
    `tracestate` would be sent on with our spans.
    """
    match = _TRACEPARENT.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    context = SpanContext(
        trace_id=int(match[1], 16),
        span_id=int(match[2], 16),
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    # False if either is all zeros.
    return context if context.is_valid else None


def new_trace_id() -> str:
    return secrets.token_hex(16)
