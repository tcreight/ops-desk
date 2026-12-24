"""The Simulated lab: a Lab whose state comes entirely from a rack definition.

For now it serves a rack as given. Issue #4 builds the rack from a Scenario.
"""

from __future__ import annotations

from ops_desk.lab.models import Host, Rack


class SimulatedLab:
    """A `LabBackend` that reads a frozen `Rack`."""

    def __init__(self, rack: Rack) -> None:
        self._rack = rack

    @property
    def rack(self) -> Rack:
        return self._rack

    def list_hosts(self) -> tuple[Host, ...]:
        # The rack and its hosts are frozen, so handing out the tuple itself
        # is safe: no caller can change the Lab through it.
        return self._rack.hosts
