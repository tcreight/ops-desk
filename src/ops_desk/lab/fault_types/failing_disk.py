"""The failing-disk Fault type: a host's disk that is wearing out.

Symptoms start 8 to 12 hours before the Lab clock and get steadily worse:
reallocated and pending sectors climb, I/O latency rises, the kernel logs read
errors, and the containers on that host wait longer for the disk.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from ops_desk.lab.fault_types.interface import FaultSite, Symptoms
from ops_desk.lab.models import Rack
from ops_desk.lab.telemetry import LogLine, SeriesKey, Timeline

_DEVICE = "/dev/sda"
# smartd reports on every 4th metric sample: every 2 hours.
_SMARTD_EVERY = 4
_MAX_PERCENT = 95.0


class FailingDisk:
    name = "failing-disk"

    def target_problem(self, target: str, rack: Rack) -> str | None:
        if any(host.name == target for host in rack.hosts):
            return None
        return f"no host named '{target}' in this Scenario; a {self.name} Fault needs a host"

    def symptoms(self, site: FaultSite) -> Symptoms:
        rng = site.rng
        host = site.target
        timeline = site.timeline
        onset = timeline.end - timedelta(hours=rng.uniform(8, 12))
        # 0 before the onset, then rising to 1 at the Lab clock.
        progress = [_progress(at, onset, timeline.end) for at in timeline.samples]

        latency_key = SeriesKey(host, "disk_io_latency_ms")
        reallocated_key = SeriesKey(host, "disk_reallocated_sectors")
        pending_key = SeriesKey(host, "disk_pending_sectors")

        # Squared progress: slow at first, then accelerating.
        added_latency = rng.uniform(180, 320)
        latency = tuple(
            round(healthy + added_latency * p * p * rng.uniform(0.85, 1.15), 1)
            for healthy, p in zip(site.metrics[latency_key], progress, strict=True)
        )
        # No jitter on the sector counts: a disk never un-reallocates a sector.
        added_reallocated = rng.uniform(60, 160)
        reallocated = tuple(
            healthy + math.floor(added_reallocated * p * p)
            for healthy, p in zip(site.metrics[reallocated_key], progress, strict=True)
        )
        added_pending = rng.uniform(16, 48)
        pending = tuple(
            healthy + math.floor(added_pending * p)
            for healthy, p in zip(site.metrics[pending_key], progress, strict=True)
        )
        metrics = {latency_key: latency, reallocated_key: reallocated, pending_key: pending}
        logs = [
            *_smartd_lines(host, timeline, reallocated, pending),
            *_kernel_lines(site, onset),
        ]

        for container in site.rack.containers:
            if container.host != host:
                continue
            key = SeriesKey(container.name, "io_wait_percent")
            container_rng = site.rng_for(container.name)
            added_wait = container_rng.uniform(25, 60)
            metrics[key] = tuple(
                round(
                    min(
                        healthy + added_wait * p * p * container_rng.uniform(0.85, 1.15),
                        _MAX_PERCENT,
                    ),
                    1,
                )
                for healthy, p in zip(site.metrics[key], progress, strict=True)
            )
            logs.extend(
                _slow_write_lines(
                    container_rng, container.name, container.service, onset, timeline.end
                )
            )
        return Symptoms(metrics=metrics, logs=tuple(logs))


def _progress(at: datetime, onset: datetime, end: datetime) -> float:
    return max(0.0, (at - onset) / (end - onset))


def _time_at(progress: float, onset: datetime, end: datetime) -> datetime:
    """The inverse of `_progress`, cut to a whole second so it never passes `end`."""
    return onset.replace(microsecond=0) + timedelta(
        seconds=int((end - onset).total_seconds() * progress)
    )


def _smartd_lines(
    host: str, timeline: Timeline, reallocated: tuple[float, ...], pending: tuple[float, ...]
) -> list[LogLine]:
    """smartd's reports, with the same counts the metrics show at that moment."""
    lines: list[LogLine] = []
    for index in range(_SMARTD_EVERY, len(timeline.samples), _SMARTD_EVERY):
        at = timeline.samples[index]
        before, now = int(reallocated[index - _SMARTD_EVERY]), int(reallocated[index])
        messages: list[str] = []
        if now > before:
            messages.append(
                "SMART Usage Attribute: 5 Reallocated_Sector_Ct raw value "
                f"changed from {before} to {now}"
            )
        if pending[index] > 0:
            messages.append(f"{int(pending[index])} Currently unreadable (pending) sectors")
        lines.extend(
            LogLine(
                at=at,
                subject=host,
                source="smartd",
                level="warning",
                message=f"Device: {_DEVICE}, {message}",
            )
            for message in messages
        )
    return lines


def _kernel_lines(site: FaultSite, onset: datetime) -> list[LogLine]:
    count = int(site.rng.uniform(12, 20))
    lines: list[LogLine] = []
    for index in range(count):
        # The square root bunches the errors towards the Lab clock.
        progress = math.sqrt((index + site.rng.random()) / count)
        sector = int(site.rng.uniform(1_000_000, 900_000_000))
        lines.append(
            LogLine(
                at=_time_at(progress, onset, site.timeline.end),
                subject=site.target,
                source="kernel",
                level="error",
                message=f"I/O error, dev sda, sector {sector} op 0x0:(READ) flags 0x0",
            )
        )
    return lines


def _slow_write_lines(
    rng: random.Random, container: str, service: str, onset: datetime, end: datetime
) -> list[LogLine]:
    """A few slow writes from one container, all in the worse half of the decline."""
    return [
        LogLine(
            at=_time_at(rng.uniform(0.5, 1), onset, end),
            subject=container,
            source=service,
            level="warning",
            message=f"slow write: fsync took {int(rng.uniform(400, 2500))} ms",
        )
        for _ in range(3)
    ]
