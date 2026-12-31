"""The Simulated lab: the only Lab backend in this repo (ADR-0001)."""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest

from ops_desk.lab.backend import LabBackend
from ops_desk.lab.base_rack import BASE_RACK
from ops_desk.lab.errors import NotModeledError
from ops_desk.lab.scenario import BASE_SCENARIO, load_scenario
from ops_desk.lab.simulated import SimulatedLab


@pytest.fixture
def base_lab() -> SimulatedLab:
    return SimulatedLab(load_scenario(BASE_SCENARIO))


@pytest.fixture
def smaller_lab(tmp_path: Path) -> SimulatedLab:
    """The Base rack without its GPU box."""
    path = tmp_path / "smaller.yaml"
    path.write_text(
        """\
name: smaller
seed: 3
lab_clock: 2026-12-01T03:00:00Z
hosts:
  remove: [gpu-1]
containers:
  remove: [llm, notebooks]
"""
    )
    return SimulatedLab(load_scenario(path))


def test_list_hosts_returns_the_racks_hosts(base_lab: SimulatedLab) -> None:
    assert base_lab.list_hosts() == BASE_RACK.hosts


def test_simulated_lab_is_a_lab_backend(base_lab: SimulatedLab) -> None:
    # The annotation is the real check: pyright strict fails this file if
    # SimulatedLab stops matching the LabBackend protocol.
    backend: LabBackend = base_lab
    assert backend.list_hosts()


def test_the_lab_keeps_its_scenarios_lab_clock(base_lab: SimulatedLab) -> None:
    assert base_lab.lab_clock == base_lab.scenario.lab_clock


def test_returned_hosts_cannot_be_changed(base_lab: SimulatedLab) -> None:
    host = base_lab.list_hosts()[0]
    with pytest.raises(pydantic.ValidationError):
        host.cpu_cores = 1  # pyright: ignore[reportAttributeAccessIssue]


def test_list_hosts_has_no_side_effects(base_lab: SimulatedLab) -> None:
    # ADR-0002: every Desk tool is read-only, so reading the Lab never changes it.
    first = base_lab.list_hosts()
    second = base_lab.list_hosts()
    assert first == second == BASE_RACK.hosts
    assert base_lab.rack == BASE_RACK


def test_get_host_returns_a_modeled_host(base_lab: SimulatedLab) -> None:
    assert base_lab.get_host("nas-1").role == "nas"


def test_get_container_returns_a_modeled_container(base_lab: SimulatedLab) -> None:
    assert base_lab.get_container("dns").service == "unbound"


def test_list_containers_returns_the_racks_containers(base_lab: SimulatedLab) -> None:
    assert base_lab.list_containers() == BASE_RACK.containers


def test_get_gpu_status_returns_the_hosts_gpus(base_lab: SimulatedLab) -> None:
    (status,) = base_lab.get_gpu_status("gpu-1")
    (gpu,) = BASE_RACK.gpus
    # The hardware comes from the rack; the readings come from the history.
    assert status.model_dump(include=set(type(gpu).model_fields)) == gpu.model_dump()


# --- Failing loudly (ADR-0006) ----------------------------------------------


def test_an_unmodeled_host_raises_a_clear_error(base_lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError) as raised:
        base_lab.get_host("pve-9")
    message = str(raised.value)
    assert "host 'pve-9' is not modeled in this Scenario" in message
    assert "gpu-1, nas-1, pve-1, pve-2, pve-3" in message


def test_a_host_the_scenario_removed_is_not_modeled(smaller_lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError, match="host 'gpu-1' is not modeled in this Scenario"):
        smaller_lab.get_host("gpu-1")


def test_an_unmodeled_container_raises_a_clear_error(smaller_lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError, match="container 'llm' is not modeled"):
        smaller_lab.get_container("llm")


def test_gpu_status_of_an_unmodeled_host_blames_the_host(smaller_lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError, match="host 'gpu-1' is not modeled"):
        smaller_lab.get_gpu_status("gpu-1")


def test_gpu_status_of_a_host_without_a_gpu_is_an_error(base_lab: SimulatedLab) -> None:
    with pytest.raises(
        NotModeledError, match="no GPU is modeled on host 'pve-1'; hosts with a GPU: gpu-1"
    ):
        base_lab.get_gpu_status("pve-1")


def test_not_modeled_is_a_lookup_error() -> None:
    # Callers that already handle LookupError (KeyError's parent) catch it too.
    assert issubclass(NotModeledError, LookupError)
