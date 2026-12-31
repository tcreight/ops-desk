"""The Fault types a Scenario may use, each behind the same interface (ADR-0006)."""

from __future__ import annotations

from collections.abc import Mapping

from ops_desk.lab.fault_types.failing_disk import FailingDisk
from ops_desk.lab.fault_types.filling_nas_volume import FillingNasVolume
from ops_desk.lab.fault_types.interface import FaultSite, FaultType, Symptoms
from ops_desk.lab.fault_types.oom_looping_container import OomLoopingContainer
from ops_desk.lab.fault_types.throttled_gpu import ThrottledGpu

_ALL: tuple[FaultType, ...] = (
    FailingDisk(),
    ThrottledGpu(),
    OomLoopingContainer(),
    FillingNasVolume(),
)

# By name. A Fault that nothing generates symptoms for must fail loudly, so a
# Scenario may only name a type listed here.
KNOWN_FAULT_TYPES: Mapping[str, FaultType] = {fault_type.name: fault_type for fault_type in _ALL}

__all__ = ["KNOWN_FAULT_TYPES", "FaultSite", "FaultType", "Symptoms"]
