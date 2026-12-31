"""The Lab backend interface: the only way the Desk reaches a Lab (ADR-0001).

The Simulated lab is the only backend in this repo. A real-rack backend, if
one is ever written, lives outside it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from ops_desk.lab.models import Container, GpuStatus, Host, Incident
from ops_desk.lab.telemetry import LogSearchResult, MetricSeries


class LabBackend(Protocol):
    """What the Desk can ask of a Lab. Every method is a read (ADR-0002).

    A method that looks something up by name raises `NotModeledError` when the
    Lab has nothing by that name. It never returns an empty result instead.
    """

    def list_hosts(self) -> tuple[Host, ...]:
        """Every host in the Lab."""
        ...

    def get_host(self, name: str) -> Host:
        """The host called `name`."""
        ...

    def list_containers(self) -> tuple[Container, ...]:
        """Every container in the Lab."""
        ...

    def get_container(self, name: str) -> Container:
        """The container called `name`."""
        ...

    def get_gpu_status(self, host: str) -> tuple[GpuStatus, ...]:
        """Every GPU in `host`, with its readings at the Lab clock.

        Each reading is the last sample of that GPU's metric series. A host with
        no GPU raises too.
        """
        ...

    def get_metric_series(
        self,
        subject: str,
        metric: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> MetricSeries:
        """One metric of one host or container. An omitted bound means all the history there is.

        Raises `NotModeledError` for an unknown subject or metric, or a window
        outside the history, and `InvalidWindowError` for a backwards window.
        """
        ...

    def search_logs(
        self,
        subject: str | None = None,
        text: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> LogSearchResult:
        """Log lines that match every filter given. Raises as `get_metric_series` does."""
        ...

    def get_incident(self, incident_id: str | None = None) -> Incident:
        """The Incident with this id, or the only one when no id is given.

        Raises `NotModeledError` if there is no such Incident, or if no id is
        given and there is more than one.
        """
        ...
