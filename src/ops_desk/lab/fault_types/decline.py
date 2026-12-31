"""The gradual decline every Fault type so far shares: from an onset to the Lab clock."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from ops_desk.lab.telemetry import Timeline


@dataclass(frozen=True)
class Decline:
    """When a Fault's symptoms start, and how far along they are at each moment."""

    onset: datetime
    end: datetime
    # One value per metric sample: 0 up to the onset, then rising steadily to
    # 1 at the Lab clock.
    progress: tuple[float, ...]

    @classmethod
    def draw(cls, rng: random.Random, timeline: Timeline) -> Decline:
        """Pick an onset 8 to 12 hours before the Lab clock.

        Call it before drawing anything else from `rng`. The order of the draws
        decides every symptom, so moving this one changes every render.
        """
        onset = timeline.end - timedelta(hours=rng.uniform(8, 12))
        length = timeline.end - onset
        return cls(
            onset=onset,
            end=timeline.end,
            progress=tuple(max(0.0, (at - onset) / length) for at in timeline.samples),
        )

    def time_at(self, progress: float) -> datetime:
        """When the decline is this far along, cut to a whole second so it never passes `end`."""
        return self.onset.replace(microsecond=0) + timedelta(
            seconds=int((self.end - self.onset).total_seconds() * progress)
        )
