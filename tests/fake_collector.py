"""An OTLP backend on a local port that keeps what it is sent, as Honeycomb would."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span


@dataclass
class FakeCollector:
    url: str = ""
    requests: list[ExportTraceServiceRequest] = field(
        default_factory=list[ExportTraceServiceRequest]
    )
    headers: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    # What it answers. Can be changed at any time.
    status: int = 200

    def spans(self, service: str) -> list[Span]:
        """Every span from one of the two commands."""
        return [
            span
            for request in self.requests
            for resource in request.resource_spans
            if values(resource.resource.attributes)["service.name"] == service
            for scope in resource.scope_spans
            for span in scope.spans
        ]

    def text(self, service: str | None = None) -> str:
        """Everything it was sent, or everything from one command, written out."""
        return "".join(
            str(resource)
            for request in self.requests
            for resource in request.resource_spans
            if service in (None, values(resource.resource.attributes)["service.name"])
        )


def values(attributes: object) -> dict[str, str | int | float]:
    found: dict[str, str | int | float] = {}
    for attribute in attributes:  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]
        assert isinstance(attribute, KeyValue)
        kind = attribute.value.WhichOneof("value")
        assert kind is not None
        found[attribute.key] = getattr(attribute.value, kind)
    return found


@contextmanager
def running_collector() -> Generator[FakeCollector]:
    collector = FakeCollector()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/traces"
            body = self.rfile.read(int(self.headers["Content-Length"]))
            collector.headers.append({name.lower(): value for name, value in self.headers.items()})
            collector.requests.append(ExportTraceServiceRequest.FromString(body))
            self.send_response(collector.status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    collector.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield collector
    finally:
        server.shutdown()
        server.server_close()
