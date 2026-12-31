"""The Simulated lab: a Lab whose state comes entirely from a Scenario (ADR-0001)."""

from __future__ import annotations

from datetime import datetime

from ops_desk.lab.errors import NotModeledError
from ops_desk.lab.history import History, generate_history
from ops_desk.lab.models import Container, GpuStatus, Host, Incident, Rack
from ops_desk.lab.scenario import Scenario
from ops_desk.lab.telemetry import LogSearchResult, MetricSeries


class SimulatedLab:
    """A `LabBackend` that serves one frozen Scenario.

    It fails loudly: asking for anything the Scenario doesn't model raises
    `NotModeledError`, never an empty or made-up value (ADR-0006).
    """

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self._history = generate_history(scenario)

    @property
    def scenario(self) -> Scenario:
        return self._scenario

    @property
    def rack(self) -> Rack:
        return self._scenario.rack

    @property
    def lab_clock(self) -> datetime:
        """The Scenario's fixed "now" (ADR-0003)."""
        return self._scenario.lab_clock

    @property
    def history(self) -> History:
        return self._history

    def list_hosts(self) -> tuple[Host, ...]:
        # The rack and its hosts are frozen, so handing out the tuple itself
        # is safe: no caller can change the Lab through it.
        return self.rack.hosts

    def get_host(self, name: str) -> Host:
        """The host called `name`. Raises `NotModeledError` if the Scenario has none."""
        for host in self.rack.hosts:
            if host.name == name:
                return host
        raise self._not_modeled("host", name, [host.name for host in self.rack.hosts])

    def list_containers(self) -> tuple[Container, ...]:
        return self.rack.containers

    def get_container(self, name: str) -> Container:
        """The container called `name`. Raises `NotModeledError` if the Scenario has none."""
        for container in self.rack.containers:
            if container.name == name:
                return container
        raise self._not_modeled("container", name, [c.name for c in self.rack.containers])

    def list_gpu_statuses(self) -> tuple[GpuStatus, ...]:
        """Every GPU in the Lab, with its readings taken from the end of the history.

        The history is the only place readings live, so this and
        `get_metric_series` can't disagree.
        """
        return tuple(
            GpuStatus(
                **gpu.model_dump(),
                temperature_c=int(self._history.latest(gpu.host, "gpu_temperature_c")),
                clock_mhz=int(self._history.latest(gpu.host, "gpu_clock_mhz")),
                utilization_percent=int(self._history.latest(gpu.host, "gpu_utilization_percent")),
                memory_used_gib=int(self._history.latest(gpu.host, "gpu_memory_used_gib")),
            )
            for gpu in self.rack.gpus
        )

    def get_gpu_status(self, host: str) -> tuple[GpuStatus, ...]:
        """The GPUs in `host`. Raises `NotModeledError` if it has none, or isn't modeled."""
        self.get_host(host)  # An unknown host is its own error, raised here.
        gpus = tuple(gpu for gpu in self.list_gpu_statuses() if gpu.host == host)
        if not gpus:
            with_gpu = ", ".join(sorted({gpu.host for gpu in self.rack.gpus})) or "none"
            raise NotModeledError(
                f"no GPU is modeled on host '{host}'; hosts with a GPU: {with_gpu}"
            )
        return gpus

    def get_metric_series(
        self,
        subject: str,
        metric: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> MetricSeries:
        return self._history.metric_series(subject, metric, start, end)

    def search_logs(
        self,
        subject: str | None = None,
        text: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> LogSearchResult:
        return self._history.search_logs(subject, text, start, end)

    def get_incident(self, incident_id: str | None = None) -> Incident:
        incidents = self._scenario.incidents
        if not incidents:
            raise NotModeledError("this Scenario has no Incident")
        ids = ", ".join(incident.id for incident in incidents)
        if incident_id is None:
            if len(incidents) == 1:
                return incidents[0]
            # Picking one would be a guess about which Investigation this is.
            raise NotModeledError(f"there is more than one Incident; ask for one by id: {ids}")
        for incident in incidents:
            if incident.id == incident_id:
                return incident
        raise NotModeledError(f"no Incident has the id '{incident_id}'; Incident ids: {ids}")

    def _not_modeled(self, kind: str, name: str, modeled: list[str]) -> NotModeledError:
        # Never put the Scenario's name in here. The On-call agent reads this
        # text, and a name like `failing-disk` is the answer.
        return NotModeledError(
            f"{kind} '{name}' is not modeled in this Scenario; "
            f"modeled {kind}s: {', '.join(sorted(modeled))}"
        )
