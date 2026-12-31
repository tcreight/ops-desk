"""The log lines a Lab has whether or not anything is wrong with it.

Routine lines are all `info`. Harmless ones are warnings and errors that mean
nothing, so that finding one doesn't prove there is a Fault. For that to hold,
no log source, level or number of lines may appear only where a Fault does:

- Every source a Fault type writes to has routine or harmless lines too, at the
  same level. That includes the kernel's errors and smartd's warnings.
- How many harmless lines a host or container logs varies, with no upper limit:
  most log a few, and a few repeat one message all day.
- Every host runs a small job on a timer, and how often varies with no upper
  limit either. So a job that runs all day, or many `info` lines, proves nothing.

What gives a real symptom away is what it says, and that it gets worse.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from datetime import timedelta
from typing import NamedTuple

from ops_desk.lab.models import Rack
from ops_desk.lab.telemetry import HISTORY_LENGTH, LogLevel, LogLine, Timeline

_HEALTH_CHECKS_PER_CONTAINER = 4

# How many harmless lines a host or container logs. One entry is drawn, so 1 and
# 2, which are listed twice, are twice as likely as 0 and 3.
_USUAL_COUNTS = (0, 1, 1, 2, 2, 3)
# The share that also repeat one message, and how often on average.
_NOISY_SHARE = 0.1
_NOISY_MINIMUM = 4
_NOISY_AVERAGE_EXTRA = 12
# How many times a day a host's small job runs on average, besides the one time
# it always does.
_JOB_AVERAGE_EXTRA_RUNS = 8
_JOBS = (
    ("package-index", "Refresh the package index"),
    ("inventory", "Record the hardware inventory"),
    ("certificates", "Renew internal certificates that are due"),
)

# A random stream of its own for each kind of line and subject, already seeded
# from the Scenario's seed.
type RngFor = Callable[[str, str], random.Random]


class _Message(NamedTuple):
    source: str
    level: LogLevel
    text: str


def background_logs(rack: Rack, timeline: Timeline, rng_for: RngFor) -> Iterator[LogLine]:
    yield from _routine_lines(rack, timeline, rng_for)
    for host in rack.hosts:
        rng = rng_for("harmless", host.name)
        yield from _harmless_lines(rng, timeline, host.name, _host_messages(rng))
    for container in rack.containers:
        rng = rng_for("harmless", container.name)
        messages = _container_messages(rng, container.service)
        yield from _harmless_lines(rng, timeline, container.name, messages)


def _routine_lines(rack: Rack, timeline: Timeline, rng_for: RngFor) -> Iterator[LogLine]:
    """Everyday lines, so a log search on a healthy host finds what a real one would."""
    for host in rack.hosts:
        rng = rng_for("logs", host.name)
        routine = (
            ("smartd", f"Device: /dev/sda, periodic check done, {int(rng.uniform(29, 41))} C"),
            ("systemd", "Finished logrotate.service - Rotate log files."),
            ("chronyd", f"System clock offset {rng.uniform(0.1, 2):.2f} ms, no step needed"),
            ("cron", "(root) CMD (run-parts /etc/cron.hourly)"),
        )
        for source, text in routine:
            yield _line(rng, timeline, host.name, _Message(source, "info", text))
        rng = rng_for("kernel", host.name)
        for _ in range(rng.randint(1, 3)):
            text = f"audit: {rng.randint(2, 9)} access profiles checked, no changes"
            yield _line(rng, timeline, host.name, _Message("kernel", "info", text))
        yield from _job_lines(rng_for("job", host.name), timeline, host.name)
    for container in rack.containers:
        rng = rng_for("logs", container.name)
        for _ in range(_HEALTH_CHECKS_PER_CONTAINER):
            text = f"health check passed in {int(rng.uniform(2, 30))} ms"
            yield _line(rng, timeline, container.name, _Message(container.service, "info", text))


def _job_lines(rng: random.Random, timeline: Timeline, host: str) -> Iterator[LogLine]:
    """A small job that runs at a fixed interval and writes next to nothing."""
    unit, description = rng.choice(_JOBS)
    interval = HISTORY_LENGTH / (1 + int(rng.expovariate(1 / _JOB_AVERAGE_EXTRA_RUNS)))
    start = timeline.start + interval * rng.random()
    while start <= timeline.end:
        at = start.replace(microsecond=0)
        done = at + timedelta(seconds=rng.randint(2, 9))
        cpu, written = rng.uniform(0.5, 2), rng.uniform(0.2, 9)
        for when, text in (
            (at, f"Starting {unit}.service - {description}..."),
            (
                done,
                f"{unit}.service: Consumed {cpu:.3f}s CPU time, {written:.1f}M written to disk.",
            ),
        ):
            if timeline.start <= when <= timeline.end:
                yield LogLine(at=when, subject=host, source="systemd", level="info", message=text)
        start += interval


def _harmless_lines(
    rng: random.Random, timeline: Timeline, subject: str, messages: tuple[_Message, ...]
) -> Iterator[LogLine]:
    for _ in range(rng.choice(_USUAL_COUNTS)):
        yield _line(rng, timeline, subject, rng.choice(messages))
    if rng.random() < _NOISY_SHARE:
        repeated = rng.choice(messages)
        # No upper limit: above one, the number of lines would prove a Fault.
        extra = int(rng.expovariate(1 / _NOISY_AVERAGE_EXTRA))
        for _ in range(_NOISY_MINIMUM + extra):
            yield _line(rng, timeline, subject, repeated)


# Each message below must be harmless on a careful reading, however often it
# repeats, and must not look like a symptom of any Fault type: nothing about
# failing disks, heat, memory, restarts or free space. Details such as a number
# of days are drawn once per subject, so its lines never contradict each other.


def _host_messages(rng: random.Random) -> tuple[_Message, ...]:
    unit = rng.choice(("node-exporter", "backup-report", "inventory"))
    return (
        _Message(
            "chronyd",
            "warning",
            "1 of 4 time sources did not answer; still synchronized to the other 3",
        ),
        _Message("cron", "warning", "(root) no mail program installed, discarding job output"),
        _Message(
            "systemd",
            "warning",
            f"{unit}.service:{rng.randint(8, 20)}: Unknown key 'ProtectHostnames' "
            "in section 'Service', ignoring",
        ),
        _Message(
            "unattended-upgrades",
            "warning",
            f"{rng.randint(2, 9)} packages held back; none is a security update",
        ),
        _Message(
            "smartd",
            "warning",
            "Device: /dev/sr0, an optical drive has no health data; not monitored",
        ),
        _Message("kernel", "warning", "audit: duplicate records suppressed"),
        _Message(
            "kernel",
            "error",
            "ACPI BIOS Error (bug): unused table entry could not be resolved; entry ignored",
        ),
        _Message(
            "kernel",
            "error",
            "bluetooth hci0: firmware file not found; the adapter is not in use",
        ),
        _Message(
            "sshd",
            "error",
            "connection closed by a port check before login; no session was opened",
        ),
    )


def _container_messages(rng: random.Random, service: str) -> tuple[_Message, ...]:
    warnings = (
        "a client connected with a deprecated protocol version; accepted",
        "usage report skipped: usage reports are turned off in the settings",
        f"running {rng.randint(2, 5)} minor releases behind the latest; "
        "none fixes a security problem",
        f"TLS certificate expires in {rng.randint(31, 49)} days; it renews automatically at 30 days",
    )
    errors = (
        "rejected a malformed request from a client; nothing was changed",
        "refused a client with an expired token; it came back with a new one and was accepted",
        "a port check closed its connection before sending a request",
    )
    return (
        *(_Message(service, "warning", text) for text in warnings),
        *(_Message(service, "error", text) for text in errors),
    )


def _line(rng: random.Random, timeline: Timeline, subject: str, message: _Message) -> LogLine:
    offset = timedelta(seconds=int(rng.random() * HISTORY_LENGTH.total_seconds()))
    return LogLine(
        at=timeline.start + offset,
        subject=subject,
        source=message.source,
        level=message.level,
        message=message.text,
    )
