"""Generated history: healthy behaviour, Fault symptoms and the queries over them (ADR-0006)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ops_desk.lab import history as history_module
from ops_desk.lab.errors import InvalidWindowError, NotModeledError
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES, FaultSite, FaultType, Symptoms
from ops_desk.lab.fault_types.failing_disk import FailingDisk
from ops_desk.lab.models import Rack
from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.lab.telemetry import SAMPLE_INTERVAL, LogLine, SeriesKey

LAB_CLOCK = datetime(2026, 12, 1, 3, tzinfo=UTC)
HISTORY_START = LAB_CLOCK - timedelta(hours=24)


def lab_from(tmp_path: Path, body: str, *, seed: int = 5) -> SimulatedLab:
    path = tmp_path / "lab.yaml"
    path.write_text(f"name: lab\nseed: {seed}\nlab_clock: 2026-12-01T03:00:00Z\n{body}")
    return SimulatedLab(load_scenario(path))


@pytest.fixture
def lab() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))


@pytest.fixture
def healthy() -> SimulatedLab:
    return SimulatedLab(load_scenario(BASE_SCENARIO))


def values(lab: SimulatedLab, subject: str, metric: str) -> list[float]:
    return [point.value for point in lab.get_metric_series(subject, metric).points]


# --- The failing-disk Fault type --------------------------------------------


def test_failing_disk_is_a_registered_fault_type() -> None:
    # The annotation is the real check: pyright fails if it stops matching.
    fault_type: FaultType = FailingDisk()
    assert isinstance(KNOWN_FAULT_TYPES[fault_type.name], FailingDisk)


@pytest.mark.parametrize("seed", range(20))
def test_a_failing_disk_gets_worse_up_to_the_lab_clock(tmp_path: Path, seed: int) -> None:
    lab = lab_from(tmp_path, "faults: [{type: failing-disk, target: nas-1}]\n", seed=seed)
    latency = values(lab, "nas-1", "disk_io_latency_ms")
    reallocated = values(lab, "nas-1", "disk_reallocated_sectors")
    # Healthy for the first 12 hours, whatever the seed.
    assert max(latency[:24]) <= 7
    assert len(set(reallocated[:24])) == 1
    assert latency[-1] > 100
    assert reallocated[-1] - reallocated[0] >= 50
    assert reallocated == sorted(reallocated), "a disk never un-reallocates a sector"


def test_smartd_reports_the_counts_the_metrics_show(lab: SimulatedLab) -> None:
    # The On-call agent cross-checks logs against metrics, so they must agree.
    lines = lab.search_logs("pve-3", "Reallocated_Sector_Ct").lines
    assert lines
    for line in lines:
        reported = float(line.message.rsplit(" ", 1)[1])
        series = lab.get_metric_series("pve-3", "disk_reallocated_sectors", line.at, line.at)
        assert [point.value for point in series.points] == [reported]


def test_containers_on_the_host_wait_for_its_disk_and_others_do_not(lab: SimulatedLab) -> None:
    for container in lab.rack.containers:
        worst = max(values(lab, container.name, "io_wait_percent"))
        slow = lab.search_logs(container.name, "slow write").lines
        if container.host == "pve-3":
            assert worst > 20
            assert slow
        else:
            assert worst < 3
            assert not slow


def test_the_fault_changes_only_its_own_symptoms(tmp_path: Path) -> None:
    sick = lab_from(tmp_path, "faults: [{type: failing-disk, target: nas-1}]\n")
    well = lab_from(tmp_path, "")
    before, after = well.history.metrics, sick.history.metrics
    assert {key for key in after if after[key] != before[key]} == {
        ("nas-1", "disk_io_latency_ms"),
        ("nas-1", "disk_reallocated_sectors"),
        ("nas-1", "disk_pending_sectors"),
    }
    assert set(well.history.logs) < set(sick.history.logs)


def test_the_packaged_incident_fires_on_a_symptom_that_was_there(lab: SimulatedLab) -> None:
    incident = lab.get_incident()
    match = re.fullmatch(r"pve-3 disk I/O latency above (\d+) ms", incident.summary)
    assert match is not None
    threshold = float(match[1])
    before, fired = lab.get_metric_series(
        "pve-3", "disk_io_latency_ms", incident.fired_at - SAMPLE_INTERVAL, incident.fired_at
    ).points
    assert before.value <= threshold < fired.value


def test_one_containers_change_leaves_its_neighbours_symptoms_alone(tmp_path: Path) -> None:
    # Each container has its own random stream, so a render diff shows only
    # what the Scenario changed.
    fault = "faults: [{type: failing-disk, target: pve-3}]\n"
    before = lab_from(tmp_path, fault).history
    after = lab_from(tmp_path, fault + "containers: {remove: [database]}\n").history
    assert after.metrics == {k: v for k, v in before.metrics.items() if k.subject != "database"}
    assert after.logs == tuple(line for line in before.logs if line.subject != "database")


# --- Healthy hosts and containers -------------------------------------------


def test_every_host_has_the_same_metrics_healthy_or_not(lab: SimulatedLab) -> None:
    # If only the target had disk metrics, asking for them would give it away.
    specs = lab.history.specs
    assert len({tuple(specs[host.name]) for host in lab.rack.hosts}) == 1
    assert len({tuple(specs[container.name]) for container in lab.rack.containers}) == 1


def test_a_healthy_lab_logs_only_routine_lines(healthy: SimulatedLab) -> None:
    lines = healthy.search_logs().lines
    assert {line.level for line in lines} == {"info"}
    names = {item.name for item in (*healthy.rack.hosts, *healthy.rack.containers)}
    assert {line.subject for line in lines} == names


def test_adding_a_host_leaves_every_other_series_unchanged(tmp_path: Path) -> None:
    # One random stream per series keeps render diffs small.
    added = (
        "hosts:\n  add:\n    - {name: pve-0, role: proxmox-node, address: 198.51.100.10, "
        "cpu_cores: 8, memory_gib: 64}\n"
    )
    before = lab_from(tmp_path, "").history
    after = lab_from(tmp_path, added).history
    assert {key: after.metrics[key] for key in before.metrics} == before.metrics
    assert set(before.logs) < set(after.logs)


def test_the_seed_changes_the_history(tmp_path: Path) -> None:
    first = lab_from(tmp_path, "", seed=1).history
    second = lab_from(tmp_path, "", seed=2).history
    assert first.metrics != second.metrics


def test_history_is_in_utc_and_ends_at_the_lab_clock(tmp_path: Path) -> None:
    path = tmp_path / "offset.yaml"
    path.write_text("name: offset\nseed: 5\nlab_clock: 2026-12-01T05:00:00+02:00\n")
    points = (
        SimulatedLab(load_scenario(path)).get_metric_series("pve-1", "cpu_usage_percent").points
    )
    assert points[-1].at.isoformat() == "2026-12-01T03:00:00+00:00"
    assert points[0].at == HISTORY_START


# --- Windows and filters ----------------------------------------------------


def test_a_window_includes_both_of_its_ends(lab: SimulatedLab) -> None:
    start, end = LAB_CLOCK - timedelta(hours=1), LAB_CLOCK
    series = lab.get_metric_series("pve-1", "cpu_usage_percent", start, end)
    assert [point.at for point in series.points] == [start, start + SAMPLE_INTERVAL, end]


def test_a_log_window_includes_both_of_its_ends(lab: SimulatedLab) -> None:
    # smartd's last report sits exactly on the Lab clock, and it is the
    # strongest evidence there is.
    assert {line.source for line in lab.search_logs("pve-3", None, LAB_CLOCK, LAB_CLOCK).lines} == {
        "smartd"
    }


def test_log_search_text_matches_the_level_too(lab: SimulatedLab) -> None:
    # Otherwise a search for "warning" finds nothing, which reads as "no warnings".
    found = lab.search_logs(text="warning").lines
    assert found
    assert all(line in found for line in lab.history.logs if line.level == "warning")


def test_log_search_filters_combine_and_ignore_case(lab: SimulatedLab) -> None:
    start = LAB_CLOCK - timedelta(hours=2)
    found = lab.search_logs("pve-3", "i/o ERROR", start).lines
    expected = [
        line
        for line in lab.history.logs
        if line.subject == "pve-3" and "I/O error" in line.message and line.at >= start
    ]
    assert expected
    assert list(found) == expected
    assert list(found) == sorted(found, key=lambda line: line.at)


def test_log_search_text_matches_the_source_too(lab: SimulatedLab) -> None:
    assert {line.source for line in lab.search_logs("pve-3", "kernel").lines} == {"kernel"}


def test_a_log_search_that_matches_nothing_is_empty(lab: SimulatedLab) -> None:
    assert lab.search_logs("pve-1", "no such text").lines == ()


# --- Failing loudly (ADR-0006) ----------------------------------------------


def test_an_unknown_subject_is_an_error(lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError, match="host or container 'pve-9' is not modeled"):
        lab.get_metric_series("pve-9", "cpu_usage_percent")
    with pytest.raises(NotModeledError, match="host or container 'pve-9' is not modeled"):
        lab.search_logs("pve-9")


def test_an_unknown_metric_lists_the_ones_there_are(lab: SimulatedLab) -> None:
    with pytest.raises(NotModeledError, match=r"metric 'uptime' is not modeled.*io_wait_percent"):
        lab.get_metric_series("dns", "uptime")


@pytest.mark.parametrize(
    ("start", "end", "error", "message"),
    [
        (None, LAB_CLOCK + timedelta(seconds=1), NotModeledError, "after the Lab clock"),
        (HISTORY_START - timedelta(seconds=1), None, NotModeledError, "before the history begins"),
        (LAB_CLOCK, HISTORY_START, InvalidWindowError, "after it ends"),
        # Converting these to UTC would overflow, so the check must come first.
        (datetime.fromisoformat("0001-01-01T00:00+14:00"), None, NotModeledError, "before the"),
        (None, datetime.fromisoformat("9999-12-31T23:59-12:00"), NotModeledError, "Lab clock"),
    ],
)
def test_a_window_outside_the_history_is_an_error(
    lab: SimulatedLab,
    start: datetime | None,
    end: datetime | None,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        lab.get_metric_series("pve-1", "cpu_usage_percent", start, end)
    with pytest.raises(error, match=message):
        lab.search_logs(start=start, end=end)


def test_a_window_between_two_samples_is_an_error_not_an_empty_series(lab: SimulatedLab) -> None:
    start = LAB_CLOCK - timedelta(minutes=20)
    with pytest.raises(NotModeledError, match="sampled every 30 minutes"):
        lab.get_metric_series("pve-1", "cpu_usage_percent", start, start + timedelta(minutes=10))


# --- Incidents --------------------------------------------------------------


def test_an_incident_is_found_by_id_or_alone(lab: SimulatedLab) -> None:
    assert lab.get_incident() == lab.get_incident("INC-1") == lab.scenario.incidents[0]


def test_an_incident_that_is_not_there_is_an_error(
    lab: SimulatedLab, healthy: SimulatedLab
) -> None:
    with pytest.raises(
        NotModeledError, match="no Incident has the id 'INC-9'; Incident ids: INC-1"
    ):
        lab.get_incident("INC-9")
    with pytest.raises(NotModeledError, match="has no Incident"):
        healthy.get_incident()


def test_two_incidents_need_an_id() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "reshaped-rack.yaml"))
    with pytest.raises(NotModeledError, match="more than one Incident; .* INC-1, INC-2"):
        lab.get_incident()
    assert lab.get_incident("INC-2").subject is None


# --- The Fault type interface -----------------------------------------------


class _StubFault:
    """A second Fault type, planted on a container and with symptoms chosen by the test."""

    name = "stub"

    def __init__(self, metrics: Mapping[SeriesKey, tuple[float, ...]], *logs: LogLine) -> None:
        self._symptoms = Symptoms(metrics=metrics, logs=logs)

    def target_problem(self, target: str, rack: Rack) -> str | None:
        return None

    def symptoms(self, site: FaultSite) -> Symptoms:
        return self._symptoms


def _lab_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault_type: FaultType
) -> SimulatedLab:
    known = {**KNOWN_FAULT_TYPES, fault_type.name: fault_type}
    monkeypatch.setattr("ops_desk.lab.scenario.KNOWN_FAULT_TYPES", known)
    monkeypatch.setattr(history_module, "KNOWN_FAULT_TYPES", known)
    return lab_from(tmp_path, "faults: [{type: stub, target: dns}]\n")


def test_another_fault_type_plugs_in_without_loader_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = SeriesKey("dns", "cpu_usage_percent")
    lab = _lab_with(tmp_path, monkeypatch, _StubFault({key: (99.0,) * 49}))
    assert set(values(lab, *key)) == {99.0}


@pytest.mark.parametrize(
    "fault_type",
    [
        _StubFault({SeriesKey("dns", "only_here"): (1.0,) * 49}),
        _StubFault({SeriesKey("dns", "cpu_usage_percent"): (1.0,)}),
        _StubFault(
            {},
            LogLine(
                at=LAB_CLOCK + timedelta(seconds=1),
                subject="dns",
                source="unbound",
                level="info",
                message="from the future",
            ),
        ),
    ],
    ids=["a metric healthy subjects lack", "too few samples", "a line after the Lab clock"],
)
def test_a_broken_fault_type_fails_when_the_lab_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault_type: FaultType
) -> None:
    with pytest.raises(ValueError, match="Fault type 'stub' wrote"):
        _lab_with(tmp_path, monkeypatch, fault_type)
