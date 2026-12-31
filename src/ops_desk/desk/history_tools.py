"""The Desk's tools for metric history, logs and the Incident.

The On-call agent reads everything here: tool descriptions, schemas, results
and errors. None of it may name what the Scenario hides.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import AwareDatetime, Field

from ops_desk.lab.backend import LabBackend
from ops_desk.lab.errors import InvalidWindowError, NotModeledError
from ops_desk.lab.models import Incident
from ops_desk.lab.telemetry import (
    CONTAINER_METRICS,
    GPU_METRICS,
    HOST_METRICS,
    LogSearchResult,
    MetricSeries,
)

# Plain aliases, not `type` statements: those become $ref entries in the input
# schema, which not every MCP client resolves.
_Start = Annotated[
    AwareDatetime | None,
    Field(description="Start of the time window, with a timezone. Omit it for the oldest history."),
]
_End = Annotated[
    AwareDatetime | None,
    Field(
        description="End of the time window, with a timezone, at or before the Lab clock "
        "(the Lab's fixed 'now'). Omit it to end at the Lab clock."
    ),
]


def _names(metrics: Iterable[str]) -> str:
    return ", ".join(metrics)


# Built from the catalogue, never from the current Scenario, so the tool list
# is the same whatever is wrong in the Lab.
_METRIC_SERIES_DESCRIPTION = (
    "Read one metric of one host or container over a time window. "
    f"Host metrics: {_names(HOST_METRICS)}. "
    f"Only on a host with a GPU: {_names(GPU_METRICS)}. "
    f"Container metrics: {_names(CONTAINER_METRICS)}."
)


@contextmanager
def _lab_errors_reach_the_client() -> Generator[None]:
    """Re-raise the Lab's own errors as `ToolError`.

    The MCP SDK passes only a `ToolError`'s message to the client. Any other
    exception counts as a crash and arrives as a bare "Error executing tool".
    """
    try:
        yield
    except (NotModeledError, InvalidWindowError) as error:
        raise ToolError(str(error)) from error


def add_history_tools(server: MCPServer, lab: LabBackend, annotations: ToolAnnotations) -> None:
    @server.tool(annotations=annotations, description=_METRIC_SERIES_DESCRIPTION)
    def get_metric_series(
        subject: Annotated[str, Field(description="Name of the host or container.")],
        metric: Annotated[str, Field(description="Name of the metric.")],
        start: _Start = None,
        end: _End = None,
    ) -> MetricSeries:
        with _lab_errors_reach_the_client():
            return lab.get_metric_series(subject, metric, start, end)

    @server.tool(annotations=annotations)
    def search_logs(
        subject: Annotated[
            str | None,
            Field(
                description="Only lines from this host or container. A host's lines don't "
                "include its containers' lines. Omit it to search the whole Lab."
            ),
        ] = None,
        text: Annotated[
            str | None,
            Field(
                description="Only lines whose level (info, warning or error), source or message "
                "contains this text, ignoring case."
            ),
        ] = None,
        start: _Start = None,
        end: _End = None,
    ) -> LogSearchResult:
        """Search log lines by host or container, time window and text, oldest first."""
        with _lab_errors_reach_the_client():
            return lab.search_logs(subject, text, start, end)

    @server.tool(annotations=annotations)
    def get_incident(
        incident_id: Annotated[
            str | None,
            Field(description="Id of the Incident. Needed only when there is more than one."),
        ] = None,
    ) -> Incident:
        """Get the Incident that started the Investigation: what fired, when, and about what."""
        with _lab_errors_reach_the_client():
            return lab.get_incident(incident_id)
