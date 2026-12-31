"""The Fault type interface: what every kind of Fault must know about itself."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ops_desk.lab.models import Rack
from ops_desk.lab.telemetry import LogLine, SeriesValues, Timeline


@dataclass(frozen=True)
class FaultSite:
    """Where and when a Fault is planted, and the history it lands on."""

    target: str
    rack: Rack
    timeline: Timeline
    # Already seeded from the Scenario's seed. It is the only allowed source of
    # variation: no wall clock, no hash() and no iterating over sets.
    rng: random.Random
    # A separate stream for each other subject the Fault touches, by name. Using
    # `rng` for those would let one container's change rewrite its neighbours.
    rng_for: Callable[[str], random.Random]
    # Every series in the Lab before this Fault, one value per `timeline.samples`.
    metrics: SeriesValues


@dataclass(frozen=True)
class Symptoms:
    """What a Fault leaves in the history."""

    # Whole series that replace the ones in `FaultSite.metrics`. Only existing
    # series may be replaced: a new metric belongs in the telemetry catalogue,
    # where every host or container it fits gets it, healthy or not.
    metrics: SeriesValues
    # Log lines to add. All must fall inside the timeline.
    logs: tuple[LogLine, ...]


class FaultType(Protocol):
    """A reusable kind of Fault. To add one, implement this and list it in KNOWN_FAULT_TYPES."""

    @property
    def name(self) -> str:
        """The name a Scenario file uses in `faults[].type`. Never shown by a Desk tool."""
        ...

    def target_problem(self, target: str, rack: Rack) -> str | None:
        """Why this Fault can't be planted on `target`, or None if it can."""
        ...

    def symptoms(self, site: FaultSite) -> Symptoms:
        """The symptoms this Fault leaves. The same `site` must always give the same answer.

        Symptom text may describe what is observed, but must never name the
        Fault type: the On-call agent reads it.
        """
        ...
