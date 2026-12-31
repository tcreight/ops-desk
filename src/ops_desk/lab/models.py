"""The things a Lab is made of.

Every model is frozen. The Desk is read-only (ADR-0002), and a frozen model
means no caller can change the Lab by editing an object it was handed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

type HostRole = Literal["proxmox-node", "nas", "gpu-box"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Host(FrozenModel):
    """A physical machine in the rack."""

    name: str
    fqdn: str
    role: HostRole
    address: str
    cpu_cores: int
    memory_gib: int


class Container(FrozenModel):
    """A container running on one of the rack's hosts."""

    name: str
    host: str
    service: str


class Gpu(FrozenModel):
    """A GPU in one of the rack's hosts: what it is, and its limits."""

    # No readings here: those are history, which a Fault can change.
    host: str
    index: int  # The GPU's position in its host, counted from 0.
    model: str
    memory_gib: int
    max_clock_mhz: int
    throttle_temperature_c: int


class GpuStatus(Gpu):
    """A GPU in one of the rack's hosts: its limits, and its readings at the Lab clock."""

    # The docstring above reaches MCP clients in the tool's output schema, so
    # this note stays a comment. There is deliberately no "throttled" field: a
    # Fault is hidden from every Desk tool. A caller compares the readings with
    # the limits to spot its symptoms.
    temperature_c: int
    clock_mhz: int
    utilization_percent: int
    memory_used_gib: int


class Rack(FrozenModel):
    """A whole rack: its hosts, the containers they run and the GPUs in them."""

    hosts: tuple[Host, ...]
    containers: tuple[Container, ...]
    gpus: tuple[Gpu, ...]


class Fault(FrozenModel):
    """A root cause planted in a Scenario. Only the grader sees it, never a Desk tool."""

    type: str
    target: str


class Incident(FrozenModel):
    """A symptom that starts an Investigation.

    `subject` is the host or container the alert is about. It is None for a
    free-form question, which is an Incident with no alert.
    """

    id: str
    summary: str
    fired_at: AwareDatetime
    subject: str | None = None
