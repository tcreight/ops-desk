"""The filling-NAS-volume Fault type: a copy job on a NAS that never removes old copies.

Symptoms start 8 to 12 hours before the Lab clock, when the job is switched on.
Every hour it writes another full copy, so the volume's usage climbs by the same
amount each time and never falls. Once the volume is full, the job fails with no
space left. The job runs on the NAS itself, because the Lab doesn't model which
containers keep their data there.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

from ops_desk.lab.fault_types.decline import Decline
from ops_desk.lab.fault_types.interface import FaultSite, Symptoms
from ops_desk.lab.models import Rack
from ops_desk.lab.telemetry import SAMPLE_INTERVAL, LogLevel, LogLine, SeriesKey, SeriesValues

_EVERY = timedelta(hours=1)
# How much of the last copy fits, as a share of one. If the volume were full just
# as a copy ended, its usage would read 100 well before the first failed write.
_LAST_COPY = (0.1, 0.9)
# How far through the decline the volume is full: always before the Lab clock.
_FULL_AT = (0.75, 0.88)
# With these sizes a copy is written at a speed a few hard disks can reach.
_VOLUME_TIB = (3, 4)
_COPY_MINUTES = (40, 50)
_UNIT = "full-copy"


@dataclass(frozen=True)
class _CopyJob:
    """The job's whole effect: metrics and log lines are both read from this."""

    start: datetime
    end: datetime
    # Percent of the volume: what is free when the job starts, and one copy.
    room: float
    copy: float
    copy_time: timedelta
    volume_gib: int

    def copied(self, at: datetime) -> float:
        """Percent of the volume the job has filled by `at`."""
        if at <= self.start:
            return 0.0
        finished, running = divmod(at - self.start, _EVERY)
        return min(self.room, self.copy * (finished + min(1.0, running / self.copy_time)))

    def gib(self, percent: float) -> float:
        return percent / 100 * self.volume_gib


class FillingNasVolume:
    name = "filling-nas-volume"

    def target_problem(self, target: str, rack: Rack) -> str | None:
        for host in rack.hosts:
            if host.name != target:
                continue
            if host.role == "nas":
                return None
            return (
                f"host '{target}' is a {host.role}; a {self.name} Fault needs a host that is a nas"
            )
        return f"no host named '{target}' in this Scenario; a {self.name} Fault needs a host"

    def symptoms(self, site: FaultSite) -> Symptoms:
        rng = site.rng
        decline = Decline.draw(rng, site.timeline)
        start = decline.time_at(0)
        usage_key = SeriesKey(site.target, "volume_usage_percent")
        used_before = [
            used
            for at, used in zip(site.timeline.samples, site.metrics[usage_key], strict=True)
            if at <= start
        ][-1]
        room = 100 - used_before
        whole, part = divmod((decline.end - start) / _EVERY * rng.uniform(*_FULL_AT), 1)
        copies = whole + min(max(part, _LAST_COPY[0]), _LAST_COPY[1])
        job = _CopyJob(
            start=start,
            end=decline.end,
            room=room,
            copy=room / copies,
            copy_time=timedelta(seconds=int(rng.uniform(*_COPY_MINUTES) * 60)),
            volume_gib=rng.choice(_VOLUME_TIB) * 1024,
        )
        return Symptoms(
            metrics=_metrics(site, job, used_before),
            logs=tuple(
                LogLine(at=at, subject=site.target, source=source, level=level, message=message)
                for at, source, level, message in _job_lines(rng, job)
                if at <= job.end
            ),
        )


def _metrics(site: FaultSite, job: _CopyJob, used_before: float) -> SeriesValues:
    usage_key = SeriesKey(site.target, "volume_usage_percent")
    writes_key = SeriesKey(site.target, "disk_write_mib_per_s")
    samples = site.timeline.samples
    # From the start of the job, nothing else on the volume grows. That keeps the
    # moment it is full the same here and in the log.
    usage = tuple(
        round(used_before + job.copied(at), 1) if at > job.start else healthy
        for at, healthy in zip(samples, site.metrics[usage_key], strict=True)
    )
    # The average since the last sample, so the writes add up to the usage.
    writes = tuple(
        round(
            healthy
            + job.gib(job.copied(at) - job.copied(at - SAMPLE_INTERVAL))
            * 1024
            / SAMPLE_INTERVAL.total_seconds(),
            1,
        )
        for at, healthy in zip(samples, site.metrics[writes_key], strict=True)
    )
    return {usage_key: usage, writes_key: writes}


def _job_lines(rng: random.Random, job: _CopyJob) -> Iterator[tuple[datetime, str, LogLevel, str]]:
    yield job.start, "systemd", "info", f"Started {_UNIT}.timer - Run {_UNIT}.service every hour."
    at = job.start
    while at <= job.end:
        yield (
            at,
            "systemd",
            "info",
            f"Starting {_UNIT}.service - Copy all of /volume1/shared to a new folder "
            "in /volume1/copies...",
        )
        written = min(job.copy, job.room - job.copied(at))
        # Reaching the end of the volume cuts a copy short; after that, every run
        # fails as soon as it tries to write.
        failed = written < job.copy
        seconds = int(job.copy_time.total_seconds() * written / job.copy)
        stopped = at + timedelta(seconds=seconds + (rng.randint(1, 4) if failed else 0))
        if failed:
            yield (
                stopped,
                "kernel",
                "error",
                f"EXT4-fs (md0): delayed block allocation failed for inode "
                f"{rng.randint(1_000_000, 90_000_000)} with error 28: no space left on device",
            )
            yield stopped, "systemd", "warning", f"{_UNIT}.service: Failed with result 'exit-code'."
        gib = round(job.gib(written), 1)
        if gib > 0:
            # systemd leaves the amount out when nothing was written.
            minutes, cpu_seconds = divmod(rng.uniform(400, 560) * written / job.copy, 60)
            cpu = f"{int(minutes)}min " * (minutes > 0) + f"{cpu_seconds:.3f}s"
            yield (
                stopped,
                "systemd",
                "info",
                f"{_UNIT}.service: Consumed {cpu} CPU time, {gib}G written to disk.",
            )
        at += _EVERY
