"""The Lab backend interface: the only way the Desk reaches a Lab (ADR-0001).

The Simulated lab is the only backend in this repo. A real-rack backend, if
one is ever written, lives outside it.
"""

from __future__ import annotations

from typing import Protocol

from ops_desk.lab.models import Host


class LabBackend(Protocol):
    """What the Desk can ask of a Lab. Every method is a read (ADR-0002)."""

    def list_hosts(self) -> tuple[Host, ...]:
        """Every host in the Lab."""
        ...
