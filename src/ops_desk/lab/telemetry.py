"""What a Lab's history is made of: metric series, log lines and the time they span.

These models are served over MCP, and their docstrings become part of each
tool's output schema. Nothing here may hint at what is hidden in a Scenario.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, NamedTuple

from pydantic import AwareDatetime

from ops_desk.lab.models import FrozenModel

type LogLevel = Literal["info", "warning", "error"]


class MetricPoint(FrozenModel):
    """One sample of a metric."""

    at: AwareDatetime
    value: float


class MetricSeries(FrozenModel):
    """One metric of one host or container, with every sample from `start` to `end`."""

    subject: str
    metric: str
    unit: str
    start: AwareDatetime
    end: AwareDatetime
    points: tuple[MetricPoint, ...]


class LogLine(FrozenModel):
    """One log line written by a host or container. `source` is the program that wrote it."""

    at: AwareDatetime
    subject: str
    source: str
    level: LogLevel
    message: str


class LogSearchResult(FrozenModel):
    """Every log line that matched, oldest first. No `lines` means nothing matched."""

    start: AwareDatetime
    end: AwareDatetime
    lines: tuple[LogLine, ...]


# --- The time a history spans -----------------------------------------------

HISTORY_LENGTH = timedelta(hours=24)
SAMPLE_INTERVAL = timedelta(minutes=30)


@dataclass(frozen=True)
class Timeline:
    """The span of a Scenario's history. It ends exactly at the Lab clock (ADR-0003)."""

    start: datetime
    end: datetime
    # When each metric is sampled. The last sample is at the Lab clock.
    samples: tuple[datetime, ...]

    @classmethod
    def ending_at(cls, lab_clock: datetime) -> Timeline:
        # UTC whatever offset the Scenario file used, so timestamps compare by eye.
        end = lab_clock.astimezone(UTC)
        start = end - HISTORY_LENGTH
        count = HISTORY_LENGTH // SAMPLE_INTERVAL + 1
        return cls(
            start=start,
            end=end,
            samples=tuple(start + SAMPLE_INTERVAL * index for index in range(count)),
        )


# --- The metrics that exist -------------------------------------------------


class SeriesKey(NamedTuple):
    """Which series: one metric of one host or container."""

    subject: str
    metric: str


type SeriesValues = Mapping[SeriesKey, tuple[float, ...]]


@dataclass(frozen=True)
class MetricSpec:
    """A metric and its healthy behaviour.

    Each subject settles at its own level between `low` and `high`, and every
    sample stays within `jitter` of that level. With `growth`, the level itself
    rises steadily by up to that much over the whole history.
    """

    unit: str
    low: float
    high: float
    jitter: float
    decimals: int = 1
    growth: float = 0


# Every host has every host metric, and likewise for containers. If a metric
# existed only where something is wrong, asking for it would give the answer away.
# GPU metrics are extra ones for the hosts that have a GPU in the rack, whether
# or not anything is wrong with it.
HOST_METRICS: Mapping[str, MetricSpec] = {
    "cpu_usage_percent": MetricSpec("percent", low=15, high=45, jitter=6),
    "memory_usage_percent": MetricSpec("percent", low=40, high=65, jitter=3),
    "disk_io_latency_ms": MetricSpec("milliseconds", low=2, high=6, jitter=1),
    # A few old, stable reallocations are normal on a healthy disk.
    "disk_reallocated_sectors": MetricSpec("sectors", low=0, high=3, jitter=0, decimals=0),
    "disk_pending_sectors": MetricSpec("sectors", low=0, high=0, jitter=0, decimals=0),
    # The average since the last sample, like a rate over a counter.
    "disk_write_mib_per_s": MetricSpec("mebibytes per second", low=2, high=12, jitter=1.5),
    # The host's data volume. It fills up a little every day and has no jitter,
    # because used space never falls unless something is deleted.
    "volume_usage_percent": MetricSpec("percent", low=55, high=75, jitter=0, growth=0.4),
}
# Whole numbers, because get_gpu_status serves the last sample of each as its
# readings. A healthy GPU stays well inside the limits in base_rack.py.
GPU_METRICS: Mapping[str, MetricSpec] = {
    "gpu_temperature_c": MetricSpec("celsius", low=58, high=70, jitter=3, decimals=0),
    "gpu_clock_mhz": MetricSpec("megahertz", low=2480, high=2570, jitter=25, decimals=0),
    "gpu_utilization_percent": MetricSpec("percent", low=45, high=65, jitter=8, decimals=0),
    "gpu_memory_used_gib": MetricSpec("gibibytes", low=18, high=24, jitter=1, decimals=0),
}
CONTAINER_METRICS: Mapping[str, MetricSpec] = {
    "cpu_usage_percent": MetricSpec("percent", low=3, high=20, jitter=2),
    # Percent of the container's own memory limit, not of its host's memory.
    "memory_usage_percent": MetricSpec("percent", low=20, high=55, jitter=3),
    "io_wait_percent": MetricSpec("percent", low=0.5, high=2, jitter=0.4),
    # How often it was restarted since it was created. A few old ones are normal.
    "restart_count": MetricSpec("restarts", low=0, high=3, jitter=0, decimals=0),
}
