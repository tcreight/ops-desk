"""The Lab backend interface: the only way the Desk reaches a Lab (ADR-0001).

The Simulated lab is the only backend in this repo. A real-rack backend, if
one is ever written, lives outside it.
"""

from __future__ import annotations

from typing import Protocol

from ops_desk.lab.models import Container, Gpu, Host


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

    def get_gpu_status(self, host: str) -> tuple[Gpu, ...]:
        """Every GPU in `host`. A host with no GPU raises too."""
        ...
