"""A Scenario's history: generated from its seed, then only ever read (ADR-0006).

Every host and container first gets a healthy history. Each Fault then lays its
symptoms over it, in file order. The history ends at the Lab clock (ADR-0003).
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial

from ops_desk.lab.errors import InvalidWindowError, NotModeledError
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES, FaultSite, Symptoms
from ops_desk.lab.models import Rack
from ops_desk.lab.scenario import Scenario
from ops_desk.lab.telemetry import (
    CONTAINER_METRICS,
    GPU_METRICS,
    HISTORY_LENGTH,
    HOST_METRICS,
    SAMPLE_INTERVAL,
    LogLevel,
    LogLine,
    LogSearchResult,
    MetricPoint,
    MetricSeries,
    MetricSpec,
    SeriesKey,
    SeriesValues,
    Timeline,
)

_HEALTH_CHECKS_PER_CONTAINER = 4


@dataclass(frozen=True)
class History:
    """Metric series and log lines up to the Lab clock. Fails loudly on anything it lacks."""

    timeline: Timeline
    # Subject, then metric name, in rack and catalogue order.
    specs: Mapping[str, Mapping[str, MetricSpec]]
    metrics: SeriesValues
    logs: tuple[LogLine, ...]

    def metric_series(
        self, subject: str, metric: str, start: datetime | None, end: datetime | None
    ) -> MetricSeries:
        self._check_subject(subject)
        spec = self.specs[subject].get(metric)
        if spec is None:
            raise NotModeledError(
                f"metric '{metric}' is not modeled for '{subject}'; "
                f"modeled metrics: {', '.join(sorted(self.specs[subject]))}"
            )
        start, end = self._window(start, end)
        values = self.metrics[SeriesKey(subject, metric)]
        points = tuple(
            MetricPoint(at=at, value=value)
            for at, value in zip(self.timeline.samples, values, strict=True)
            if start <= at <= end
        )
        if not points:
            # An empty series would look like a gap in the Lab's monitoring.
            minutes = SAMPLE_INTERVAL // timedelta(minutes=1)
            raise NotModeledError(
                f"no sample falls between {start.isoformat()} and {end.isoformat()}; "
                f"metrics are sampled every {minutes} minutes up to "
                f"{self.timeline.end.isoformat()}, so ask for a wider window"
            )
        return MetricSeries(
            subject=subject, metric=metric, unit=spec.unit, start=start, end=end, points=points
        )

    def latest(self, subject: str, metric: str) -> float:
        """The sample at the Lab clock."""
        return self.metrics[SeriesKey(subject, metric)][-1]

    def search_logs(
        self, subject: str | None, text: str | None, start: datetime | None, end: datetime | None
    ) -> LogSearchResult:
        if subject is not None:
            self._check_subject(subject)
        start, end = self._window(start, end)
        wanted = (text or "").casefold()
        lines = tuple(
            line
            for line in self.logs
            if start <= line.at <= end
            and (subject is None or line.subject == subject)
            and wanted in f"{line.level} {line.source}: {line.message}".casefold()
        )
        return LogSearchResult(start=start, end=end, lines=lines)

    def _check_subject(self, subject: str) -> None:
        if subject not in self.specs:
            raise NotModeledError(
                f"host or container '{subject}' is not modeled in this Scenario; "
                f"modeled hosts and containers: {', '.join(sorted(self.specs))}"
            )

    def _window(self, start: datetime | None, end: datetime | None) -> tuple[datetime, datetime]:
        """The window to read, in UTC. An omitted bound means as far as the history goes."""
        start = self.timeline.start if start is None else start
        end = self.timeline.end if end is None else end
        if end > self.timeline.end:
            raise NotModeledError(
                f"the window ends at {end.isoformat()}, after the Lab clock "
                f"({self.timeline.end.isoformat()}); nothing after the Lab clock has happened yet"
            )
        if start > end:
            raise InvalidWindowError(
                f"the window starts at {start.isoformat()}, after it ends at {end.isoformat()}"
            )
        if start < self.timeline.start:
            # Cutting the window short without a word would pass off "not
            # modeled" as "nothing happened".
            raise NotModeledError(
                f"the window starts at {start.isoformat()}, before the history begins "
                f"({self.timeline.start.isoformat()})"
            )
        # Converted only after the checks: a date at the edge of what datetime can
        # hold would overflow here instead of getting a clear error.
        return start.astimezone(UTC), end.astimezone(UTC)


def generate_history(scenario: Scenario) -> History:
    """Generate the whole history. The same Scenario always gives the same one."""
    rack = scenario.rack
    timeline = Timeline.ending_at(scenario.lab_clock)
    specs = _specs_for(rack)

    metrics = dict(_healthy_metrics(scenario.seed, timeline, specs))
    logs = [
        *_routine_logs(scenario.seed, timeline, rack),
        *_harmless_warnings(scenario.seed, timeline, rack),
    ]
    for fault in scenario.faults:
        symptoms = KNOWN_FAULT_TYPES[fault.type].symptoms(
            FaultSite(
                target=fault.target,
                rack=rack,
                timeline=timeline,
                rng=_rng(scenario.seed, "fault", fault.type, fault.target),
                rng_for=partial(_rng, scenario.seed, "fault", fault.type, fault.target),
                metrics=metrics,
            )
        )
        _check_symptoms(fault.type, symptoms, metrics, timeline)
        metrics = {**metrics, **symptoms.metrics}
        logs.extend(symptoms.logs)
    # The sort is stable, so lines from the same second keep their generated order.
    logs.sort(key=lambda line: line.at)
    return History(timeline=timeline, specs=specs, metrics=metrics, logs=tuple(logs))


def _specs_for(rack: Rack) -> dict[str, Mapping[str, MetricSpec]]:
    """Which metrics each host and container has.

    Only the rack decides. It never sees the Faults, so which metrics exist
    can't give one away.
    """
    with_gpu = [gpu.host for gpu in rack.gpus]
    for host in with_gpu:
        if with_gpu.count(host) > 1:
            # Two GPUs would share one series, and so always read the same.
            raise ValueError(f"more than one GPU in '{host}'; GPU metrics are named per host")
    specs: dict[str, Mapping[str, MetricSpec]] = {
        host.name: {**HOST_METRICS, **GPU_METRICS} if host.name in with_gpu else HOST_METRICS
        for host in rack.hosts
    }
    return specs | {container.name: CONTAINER_METRICS for container in rack.containers}


def _rng(seed: int, *parts: str) -> random.Random:
    """A random stream of its own for each thing generated.

    Separate streams mean adding a host or a metric leaves every other series
    unchanged, which keeps render diffs small. Random hashes a string seed with
    SHA-512, so unlike hash() it doesn't vary with PYTHONHASHSEED.
    """
    return random.Random("/".join([str(seed), *parts]))


def _healthy_metrics(
    seed: int, timeline: Timeline, specs: Mapping[str, Mapping[str, MetricSpec]]
) -> Iterator[tuple[SeriesKey, tuple[float, ...]]]:
    for subject, metrics in specs.items():
        for metric, spec in metrics.items():
            rng = _rng(seed, "metric", subject, metric)
            level = rng.uniform(spec.low, spec.high)
            yield (
                SeriesKey(subject, metric),
                tuple(
                    round(level + rng.uniform(-spec.jitter, spec.jitter), spec.decimals)
                    for _ in timeline.samples
                ),
            )


def _routine_logs(seed: int, timeline: Timeline, rack: Rack) -> Iterator[LogLine]:
    """Everyday lines, so a log search on a healthy host finds what a real one would."""
    for host in rack.hosts:
        rng = _rng(seed, "logs", host.name)
        routine = (
            ("smartd", f"Device: /dev/sda, periodic check done, {int(rng.uniform(29, 41))} C"),
            ("systemd", "Finished logrotate.service - Rotate log files."),
            ("chronyd", f"System clock offset {rng.uniform(0.1, 2):.2f} ms, no step needed"),
            ("cron", "(root) CMD (run-parts /etc/cron.hourly)"),
        )
        for source, message in routine:
            yield _line(rng, timeline, host.name, source, "info", message)
    for container in rack.containers:
        rng = _rng(seed, "logs", container.name)
        for _ in range(_HEALTH_CHECKS_PER_CONTAINER):
            message = f"health check passed in {int(rng.uniform(2, 30))} ms"
            yield _line(rng, timeline, container.name, container.service, "info", message)


def _harmless_warnings(seed: int, timeline: Timeline, rack: Rack) -> Iterator[LogLine]:
    """One warning that means nothing from every host and container, Fault or no Fault.

    Without these, any warning at all would prove there is a Fault. Every
    subject has one, so having one says nothing about the subject either. Each
    message must be harmless on a careful reading and must not look like a
    symptom of any Fault type, such as one about a disk, memory or a restart.
    """
    for host in rack.hosts:
        rng = _rng(seed, "warnings", host.name)
        unit = rng.choice(("node-exporter", "backup-report", "inventory"))
        source, message = rng.choice(
            (
                (
                    "chronyd",
                    "1 of 4 time sources did not answer; still synchronized to the other 3",
                ),
                ("cron", "(root) no mail program installed, discarding job output"),
                (
                    "systemd",
                    f"{unit}.service:{rng.randint(8, 20)}: Unknown key 'ProtectHostnames' "
                    "in section 'Service', ignoring",
                ),
                (
                    "unattended-upgrades",
                    f"{rng.randint(2, 9)} packages held back; none is a security update",
                ),
            )
        )
        yield _line(rng, timeline, host.name, source, "warning", message)
    for container in rack.containers:
        rng = _rng(seed, "warnings", container.name)
        message = rng.choice(
            (
                "a client connected with a deprecated protocol version; accepted",
                "update check skipped: update checks are turned off in the settings",
                f"running {rng.randint(2, 5)} minor releases behind the latest; "
                "none fixes a security problem",
                f"TLS certificate expires in {rng.randint(31, 49)} days; "
                "it renews automatically at 30 days",
            )
        )
        yield _line(rng, timeline, container.name, container.service, "warning", message)


def _line(
    rng: random.Random,
    timeline: Timeline,
    subject: str,
    source: str,
    level: LogLevel,
    message: str,
) -> LogLine:
    offset = timedelta(seconds=int(rng.random() * HISTORY_LENGTH.total_seconds()))
    return LogLine(
        at=timeline.start + offset, subject=subject, source=source, level=level, message=message
    )


def _check_symptoms(
    type_name: str, symptoms: Symptoms, metrics: SeriesValues, timeline: Timeline
) -> None:
    """Catch a broken Fault type when the Scenario loads, not in the middle of an Investigation."""
    for key, values in symptoms.metrics.items():
        if key not in metrics:
            raise ValueError(f"Fault type '{type_name}' wrote a series no healthy Lab has: {key}")
        if len(values) != len(timeline.samples):
            raise ValueError(f"Fault type '{type_name}' wrote {key} with {len(values)} samples")
    subjects = {key.subject for key in metrics}
    for line in symptoms.logs:
        if line.subject not in subjects or not timeline.start <= line.at <= timeline.end:
            raise ValueError(f"Fault type '{type_name}' wrote a line outside the history: {line}")
