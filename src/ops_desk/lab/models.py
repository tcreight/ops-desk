"""The things a Lab is made of.

Every model is frozen. The Desk is read-only (ADR-0002), and a frozen model
means no caller can change the Lab by editing an object it was handed.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

type HostRole = Literal["proxmox-node", "nas", "gpu-box"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Host(_Frozen):
    """A physical machine in the rack."""

    name: str
    fqdn: str
    role: HostRole
    address: str
    cpu_cores: int
    memory_gib: int


class Container(_Frozen):
    """A container running on one of the rack's hosts."""

    name: str
    host: str
    service: str


class Rack(_Frozen):
    """A whole rack: its hosts and the containers they run."""

    hosts: tuple[Host, ...]
    containers: tuple[Container, ...]
