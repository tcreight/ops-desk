"""The Simulated lab: a Lab whose state comes entirely from a Scenario (ADR-0001)."""

from __future__ import annotations

from datetime import datetime

from ops_desk.lab.errors import NotModeledError
from ops_desk.lab.models import Container, Gpu, Host, Rack
from ops_desk.lab.scenario import Scenario


class SimulatedLab:
    """A `LabBackend` that serves one frozen Scenario.

    It fails loudly: asking for anything the Scenario doesn't model raises
    `NotModeledError`, never an empty or made-up value (ADR-0006).
    """

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario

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

    def get_gpu_status(self, host: str) -> tuple[Gpu, ...]:
        """The GPUs in `host`. Raises `NotModeledError` if it has none, or isn't modeled."""
        self.get_host(host)  # An unknown host is its own error, raised here.
        gpus = tuple(gpu for gpu in self.rack.gpus if gpu.host == host)
        if not gpus:
            with_gpu = ", ".join(sorted({gpu.host for gpu in self.rack.gpus})) or "none"
            raise NotModeledError(
                f"no GPU is modeled on host '{host}'; hosts with a GPU: {with_gpu}"
            )
        return gpus

    def _not_modeled(self, kind: str, name: str, modeled: list[str]) -> NotModeledError:
        return NotModeledError(
            f"{kind} '{name}' is not modeled in Scenario '{self._scenario.name}'; "
            f"modeled {kind}s: {', '.join(sorted(modeled))}"
        )
