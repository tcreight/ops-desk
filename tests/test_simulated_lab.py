"""The Simulated lab: the only Lab backend in this repo (ADR-0001)."""

from __future__ import annotations

import pydantic
import pytest

from ops_desk.lab.backend import LabBackend
from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.simulated import SimulatedLab


def test_list_hosts_returns_the_racks_hosts() -> None:
    assert SimulatedLab(BASE_RACK).list_hosts() == BASE_RACK.hosts


def test_simulated_lab_is_a_lab_backend() -> None:
    # The annotation is the real check: pyright strict fails this file if
    # SimulatedLab stops matching the LabBackend protocol.
    backend: LabBackend = SimulatedLab(BASE_RACK)
    assert backend.list_hosts()


def test_returned_hosts_cannot_be_changed() -> None:
    host = SimulatedLab(BASE_RACK).list_hosts()[0]
    with pytest.raises(pydantic.ValidationError):
        host.cpu_cores = 1  # pyright: ignore[reportAttributeAccessIssue]


def test_list_hosts_has_no_side_effects() -> None:
    # ADR-0002: every Desk tool is read-only, so reading the Lab never changes it.
    lab = SimulatedLab(BASE_RACK)
    first = lab.list_hosts()
    second = lab.list_hosts()
    assert first == second == BASE_RACK.hosts
    assert lab.rack == BASE_RACK
