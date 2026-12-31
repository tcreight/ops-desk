"""The OOM-looping-container Fault type: a container that leaks memory until it is killed.

Symptoms start 8 to 12 hours before the Lab clock. The container's memory use
climbs from its usual level to its limit, the kernel kills it, systemd starts it
again, and the climb begins again a little faster. Its load doesn't change, and
its host has memory to spare: only the container's own limit is reached.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from itertools import pairwise

from ops_desk.lab.fault_types.decline import Decline
from ops_desk.lab.fault_types.interface import FaultSite, Symptoms
from ops_desk.lab.models import Container, Rack
from ops_desk.lab.telemetry import LogLevel, LogLine, SeriesKey

# How long one climb takes, in minutes: at the onset, and at the Lab clock. Even
# the shortest is long enough for the 30-minute samples to show the climb.
_FIRST_CLIMB = (110, 140)
_LAST_CLIMB = (55, 70)
_LIMITS_MIB = (1024, 2048, 4096)
# A limit is at most this share of its host's memory, however small the host is.
_LARGEST_SHARE_OF_HOST = 1 / 16


class OomLoopingContainer:
    name = "oom-looping-container"

    def target_problem(self, target: str, rack: Rack) -> str | None:
        if any(container.name == target for container in rack.containers):
            return None
        if any(host.name == target for host in rack.hosts):
            return f"'{target}' is a host; an {self.name} Fault needs a container"
        return f"no container named '{target}' in this Scenario; an {self.name} Fault needs a container"

    def symptoms(self, site: FaultSite) -> Symptoms:
        rng = site.rng
        container = next(c for c in site.rack.containers if c.name == site.target)
        host = next(h for h in site.rack.hosts if h.name == container.host)
        decline = Decline.draw(rng, site.timeline)
        host_mib = host.memory_gib * 1024
        limit_mib = min(rng.choice(_LIMITS_MIB), int(host_mib * _LARGEST_SHARE_OF_HOST))

        memory_key = SeriesKey(container.name, "memory_usage_percent")
        restarts_key = SeriesKey(container.name, "restart_count")
        host_memory_key = SeriesKey(host.name, "memory_usage_percent")

        # Each climb runs from one turn to the next. The first turn is the onset
        # and every later one is a kill. The last is still to come at the Lab clock.
        turns = _turns(rng, decline)
        kills = [at for at in turns[1:] if at <= decline.end]

        memory = tuple(
            round(healthy + (100 - healthy) * _climbed(turns, at), 1)
            for healthy, at in zip(site.metrics[memory_key], site.timeline.samples, strict=True)
        )
        restarts = tuple(
            healthy + sum(kill <= at for kill in kills)
            for healthy, at in zip(site.metrics[restarts_key], site.timeline.samples, strict=True)
        )
        # The host's memory holds the container's, so it moves by the same amount.
        host_memory = tuple(
            round(min(100.0, before + (now - healthy) * limit_mib / host_mib), 1)
            for before, now, healthy in zip(
                site.metrics[host_memory_key], memory, site.metrics[memory_key], strict=True
            )
        )
        return Symptoms(
            metrics={
                memory_key: memory,
                restarts_key: restarts,
                host_memory_key: host_memory,
            },
            logs=_kill_lines(rng, container, kills, limit_mib, int(restarts[0])),
        )


def _turns(rng: random.Random, decline: Decline) -> list[datetime]:
    """The onset, every kill, and the first kill after the Lab clock."""
    first, last = rng.uniform(*_FIRST_CLIMB), rng.uniform(*_LAST_CLIMB)
    start = decline.time_at(0)
    turns = [start]
    while turns[-1] <= decline.end:
        progress = (turns[-1] - start) / (decline.end - start)
        minutes = first + (last - first) * progress
        # Whole seconds, like every log line.
        turns.append(turns[-1] + timedelta(seconds=int(minutes * 60)))
    return turns


def _climbed(turns: list[datetime], at: datetime) -> float:
    """How far from its usual memory use to its limit the container is, from 0 to 1."""
    for begin, end in pairwise(turns):
        if begin <= at < end:
            return (at - begin) / (end - begin)
    return 0.0  # Before the onset.


def _kill_lines(
    rng: random.Random,
    container: Container,
    kills: list[datetime],
    limit_mib: int,
    restarts_before: int,
) -> tuple[LogLine, ...]:
    """What the host and the container log each time, with the restart count the metric shows."""
    unit = f"container-{container.name}.service"
    limit_kib = limit_mib * 1024
    pid = rng.randint(20_000, 400_000)
    lines: list[LogLine] = []
    for count, at in enumerate(kills, start=restarts_before + 1):
        # Process ids only go up between reboots.
        pid += rng.randint(2_000, 9_000)
        resident_kib = int(limit_kib * rng.uniform(0.97, 0.995))
        events: tuple[tuple[str, str, LogLevel, str], ...] = (
            (
                container.host,
                "kernel",
                "error",
                f"Memory cgroup out of memory: Killed process {pid} ({container.service}), "
                f"anon-rss {resident_kib} kB; container {container.name} "
                f"is limited to {limit_kib} kB",
            ),
            (container.host, "systemd", "warning", f"{unit}: Failed with result 'oom-kill'."),
            (
                container.host,
                "systemd",
                "info",
                f"{unit}: Scheduled restart job, restart counter is at {count}.",
            ),
            (
                container.name,
                container.service,
                "warning",
                "started after an unclean stop; the last run left no shutdown record",
            ),
        )
        lines.extend(
            LogLine(at=at, subject=subject, source=source, level=level, message=message)
            for subject, source, level, message in events
        )
    return tuple(lines)
