"""Generated history: healthy behaviour, Fault symptoms and the queries over them (ADR-0006)."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from importlib.resources.abc import Traversable
from pathlib import Path

import pytest

from ops_desk.lab import history as history_module
from ops_desk.lab.errors import InvalidWindowError, NotModeledError
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES, FaultSite, FaultType, Symptoms
from ops_desk.lab.fault_types.decline import Decline
from ops_desk.lab.fault_types.failing_disk import FailingDisk
from ops_desk.lab.fault_types.throttled_gpu import ThrottledGpu
from ops_desk.lab.models import Rack
from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, ScenarioError, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.lab.telemetry import (
    CONTAINER_METRICS,
    GPU_METRICS,
    HOST_METRICS,
    SAMPLE_INTERVAL,
    LogLine,
    SeriesKey,
    Timeline,
)
from tests.helpers import SCENARIO_FILES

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


# --- The throttled-GPU Fault type -------------------------------------------

THROTTLED = "faults: [{type: throttled-gpu, target: gpu-1}]\n"


@pytest.fixture
def hot() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / "throttled-gpu.yaml"))


def test_throttled_gpu_is_a_registered_fault_type() -> None:
    fault_type: FaultType = ThrottledGpu()
    assert isinstance(KNOWN_FAULT_TYPES[fault_type.name], ThrottledGpu)


@pytest.mark.parametrize("seed", range(20))
def test_a_hot_gpu_slows_down_only_once_it_reaches_its_limit(tmp_path: Path, seed: int) -> None:
    lab = lab_from(tmp_path, THROTTLED, seed=seed)
    (gpu,) = lab.rack.gpus
    temperature = values(lab, "gpu-1", "gpu_temperature_c")
    clock = values(lab, "gpu-1", "gpu_clock_mhz")
    utilization = values(lab, "gpu-1", "gpu_utilization_percent")
    # Healthy for the first 12 hours, whatever the seed.
    assert max(temperature[:24]) < gpu.throttle_temperature_c - 10
    assert min(clock[:24]) > gpu.max_clock_mhz * 0.9
    # At the Lab clock: at its limit, slow and busy. An idle GPU is slow too,
    # so the utilization is what tells the two apart.
    assert abs(temperature[-1] - gpu.throttle_temperature_c) <= 2
    assert clock[-1] < gpu.max_clock_mhz * 0.7
    assert utilization[-1] > 90
    # Heat is the cause, so every slow sample is a hot one.
    slow = [t for t, c in zip(temperature, clock, strict=True) if c < gpu.max_clock_mhz * 0.9]
    assert min(slow) >= gpu.throttle_temperature_c - 2
    assert all(0 <= value <= 100 for value in utilization)


@pytest.mark.parametrize("seed", range(20))
def test_the_driver_log_reports_what_the_metrics_show(tmp_path: Path, seed: int) -> None:
    lab = lab_from(tmp_path, THROTTLED, seed=seed)
    lines = lab.search_logs("gpu-1", "clock held at").lines
    assert lines
    for line in lines:
        match = re.search(r"temperature (\d+) C .* clock held at (\d+) MHz", line.message)
        assert match is not None
        for metric, reported in zip(
            ("gpu_temperature_c", "gpu_clock_mhz"), match.groups(), strict=True
        ):
            (point,) = lab.get_metric_series("gpu-1", metric, line.at, line.at).points
            assert point.value == float(reported)


@pytest.mark.parametrize("seed", range(20))
def test_the_driver_logs_only_a_clock_no_healthy_gpu_has(tmp_path: Path, seed: int) -> None:
    # A healthy clock can be as low as 2455 MHz. A warning about a clock near
    # that would contradict the metrics, where nothing looks wrong yet.
    lab = lab_from(tmp_path, THROTTLED, seed=seed)
    lines = lab.search_logs("gpu-1", "clock held at").lines
    reported = [int(line.message.split("clock held at ")[1].split()[0]) for line in lines]
    assert max(reported) < 2455 - 100
    # Once it starts it reports every hour, up to the Lab clock.
    assert len(lines) >= 4
    assert [line.at for line in lines] == [
        LAB_CLOCK - timedelta(hours=hours) for hours in reversed(range(len(lines)))
    ]


def test_a_throttled_gpu_changes_only_its_own_symptoms(tmp_path: Path) -> None:
    sick, well = lab_from(tmp_path, THROTTLED), lab_from(tmp_path, "")
    before, after = well.history.metrics, sick.history.metrics
    assert {key for key in after if after[key] != before[key]} == {
        ("gpu-1", "gpu_temperature_c"),
        ("gpu-1", "gpu_clock_mhz"),
        ("gpu-1", "gpu_utilization_percent"),
    }
    added = set(sick.history.logs) - set(well.history.logs)
    assert set(well.history.logs) < set(sick.history.logs)
    assert {(line.subject, line.source, line.level) for line in added} == {
        ("gpu-1", "kernel", "warning")
    }


def test_the_packaged_gpu_incident_fires_on_a_symptom_that_was_there(hot: SimulatedLab) -> None:
    incident = hot.get_incident()
    match = re.fullmatch(r"gpu-1 GPU clock below (\d+) MHz", incident.summary)
    assert match is not None
    series = hot.get_metric_series("gpu-1", "gpu_clock_mhz", end=incident.fired_at).points
    *before, fired = series
    assert fired.at == incident.fired_at
    assert fired.value < float(match[1]) <= min(point.value for point in before)


@pytest.mark.parametrize(
    ("target", "problem"),
    [
        ("nas-1", "host 'nas-1' has no GPU"),
        ("llm", "no host named 'llm'"),
        ("pve-9", "no host named 'pve-9'"),
    ],
)
def test_a_throttled_gpu_needs_a_host_with_a_gpu(tmp_path: Path, target: str, problem: str) -> None:
    with pytest.raises(ScenarioError, match=rf"faults\[0\]\.target: {problem}"):
        lab_from(tmp_path, f"faults: [{{type: throttled-gpu, target: {target}}}]\n")


def test_two_fault_types_share_a_scenario(tmp_path: Path) -> None:
    both = lab_from(
        tmp_path,
        "faults:\n  - {type: failing-disk, target: gpu-1}\n"
        "  - {type: throttled-gpu, target: gpu-1}\n",
    )
    assert values(both, "gpu-1", "disk_io_latency_ms")[-1] > 100
    assert both.get_gpu_status("gpu-1")[0].clock_mhz < 2000


# --- GPU readings have one source: the history ------------------------------


@pytest.mark.parametrize("scenario", SCENARIO_FILES, ids=lambda entry: entry.name)
def test_gpu_status_is_the_last_sample_of_each_series(scenario: Traversable) -> None:
    lab = SimulatedLab(load_scenario(scenario))
    for gpu in lab.rack.gpus:
        (status,) = lab.get_gpu_status(gpu.host)
        # Every GPU metric has its reading, under the same name.
        for metric in GPU_METRICS:
            last = lab.get_metric_series(gpu.host, metric, LAB_CLOCK, LAB_CLOCK).points[0]
            assert getattr(status, _READING_FIELDS[metric]) == last.value


_READING_FIELDS = {
    "gpu_temperature_c": "temperature_c",
    "gpu_clock_mhz": "clock_mhz",
    "gpu_utilization_percent": "utilization_percent",
    "gpu_memory_used_gib": "memory_used_gib",
}


@pytest.mark.parametrize("seed", range(20))
def test_a_gpu_without_a_fault_is_healthy_all_day(tmp_path: Path, seed: int) -> None:
    lab = lab_from(tmp_path, "", seed=seed)
    (gpu,) = lab.rack.gpus
    assert max(values(lab, "gpu-1", "gpu_temperature_c")) < gpu.throttle_temperature_c - 10
    clock = values(lab, "gpu-1", "gpu_clock_mhz")
    assert gpu.max_clock_mhz * 0.9 < min(clock) <= max(clock) <= gpu.max_clock_mhz
    assert max(values(lab, "gpu-1", "gpu_utilization_percent")) < 90
    assert max(values(lab, "gpu-1", "gpu_memory_used_gib")) <= gpu.memory_gib


def test_two_gpus_in_one_host_fail_loudly() -> None:
    # The metrics are named per host, so a second GPU would share the first's.
    scenario = load_scenario(BASE_SCENARIO)
    (gpu,) = scenario.rack.gpus
    rack = scenario.rack.model_copy(update={"gpus": (gpu, gpu.model_copy(update={"index": 1}))})
    with pytest.raises(ValueError, match="more than one GPU in 'gpu-1'"):
        SimulatedLab(scenario.model_copy(update={"rack": rack}))


# --- The Scenario whose Incident is a false alarm ---------------------------


def test_the_false_alarm_is_a_real_symptom_of_nothing() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "false-alarm.yaml"))
    assert lab.scenario.faults == ()
    incident = lab.get_incident()
    match = re.fullmatch(r"nas-1 disk has (\d+) reallocated sectors", incident.summary)
    assert match is not None
    # Real: the count is what the metric shows, and it was reported by a disk check.
    assert set(values(lab, "nas-1", "disk_reallocated_sectors")) == {float(match[1])}
    checks = lab.search_logs("nas-1", "smartd", incident.fired_at, incident.fired_at).lines
    assert len(checks) == 1
    # Harmless: the count never moved, and nothing else about the disk is off.
    assert set(values(lab, "nas-1", "disk_pending_sectors")) == {0}
    assert max(values(lab, "nas-1", "disk_io_latency_ms")) <= 7
    assert_only_harmless_warnings(lab)
    # The alert fires in the second the day's only disk check ran.
    assert lab.search_logs("nas-1", "smartd").lines == checks
    # The alert picks out nas-1 for a reason: no other disk comes close.
    others = [host.name for host in lab.rack.hosts if host.name != "nas-1"]
    assert max(lab.history.latest(host, "disk_reallocated_sectors") for host in others) <= 1
    # A harmless warning close by, so "a warning near the alert" proves nothing.
    before = incident.fired_at - timedelta(minutes=10)
    assert lab.search_logs("nas-1", "warning", before, incident.fired_at).lines


# --- Healthy hosts and containers -------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIO_FILES, ids=lambda entry: entry.name)
def test_the_rack_alone_decides_which_metrics_exist(scenario: Traversable) -> None:
    # If only a Fault's target had disk or GPU metrics, asking for them would
    # give it away. So every host has the same ones, plus the GPU ones exactly
    # where the rack has a GPU, and removing the Faults changes none of it.
    loaded = load_scenario(scenario)
    with_gpu = {gpu.host for gpu in loaded.rack.gpus}
    expected = {
        host.name: [*HOST_METRICS, *(GPU_METRICS if host.name in with_gpu else ())]
        for host in loaded.rack.hosts
    } | {container.name: [*CONTAINER_METRICS] for container in loaded.rack.containers}
    for faults in (loaded.faults, ()):
        history = SimulatedLab(loaded.model_copy(update={"faults": faults})).history
        assert {subject: list(specs) for subject, specs in history.specs.items()} == expected
        assert set(history.metrics) == {(s, m) for s, names in expected.items() for m in names}


def test_a_gpu_metric_of_a_host_without_a_gpu_is_an_error(tmp_path: Path) -> None:
    # It follows the GPU, not the role: a Scenario can't give a new gpu-box a GPU.
    added = (
        "hosts:\n  add:\n    - {name: gpu-2, role: gpu-box, address: 198.51.100.32, "
        "cpu_cores: 8, memory_gib: 64}\n"
    )
    lab = lab_from(tmp_path, added)
    for host in ("nas-1", "gpu-2"):
        with pytest.raises(
            NotModeledError, match=f"metric 'gpu_clock_mhz' is not modeled for '{host}'"
        ):
            lab.get_metric_series(host, "gpu_clock_mhz")


# Every warning a healthy host or container may log, spelled out here so that a
# new or reworded one has to be judged harmless again. (source, message)
HARMLESS_HOST_WARNINGS = (
    ("chronyd", r"1 of 4 time sources did not answer; still synchronized to the other 3"),
    ("cron", r"\(root\) no mail program installed, discarding job output"),
    ("systemd", r"\S+\.service:\d+: Unknown key 'ProtectHostnames' in section 'Service', ignoring"),
    ("unattended-upgrades", r"[2-9] packages held back; none is a security update"),
)
HARMLESS_CONTAINER_WARNINGS = (
    r"a client connected with a deprecated protocol version; accepted",
    r"update check skipped: update checks are turned off in the settings",
    r"running [2-5] minor releases behind the latest; none fixes a security problem",
    r"TLS certificate expires in (3[1-9]|4\d) days; it renews automatically at 30 days",
)
# What the Fault types leave behind, including the planned OOM-looping
# container and filling NAS volume.
SYMPTOM_WORDS = re.compile(
    r"disk|sector|smart|i/o|read|writ|fsync|slow|latency|gpu|clock|temperature|throttl|hot|"
    r"memory|oom|kill|exit|crash|restart|start|loop|volume|space|full|quota|capacity|storage",
    re.IGNORECASE,
)


def assert_only_harmless_warnings(lab: SimulatedLab) -> None:
    """Every line is routine, except one harmless warning from each host and container."""
    unusual = [line for line in lab.history.logs if line.level != "info"]
    assert {line.level for line in unusual} == {"warning"}
    names = [item.name for item in (*lab.rack.hosts, *lab.rack.containers)]
    assert sorted(line.subject for line in unusual) == sorted(names)
    services = {container.name: container.service for container in lab.rack.containers}
    for line in unusual:
        if line.subject in services:
            assert line.source == services[line.subject]
            allowed = HARMLESS_CONTAINER_WARNINGS
        else:
            allowed = tuple(
                text for source, text in HARMLESS_HOST_WARNINGS if source == line.source
            )
        assert any(re.fullmatch(text, line.message) for text in allowed), line
        assert not SYMPTOM_WORDS.search(f"{line.source}: {line.message}"), line


@pytest.mark.parametrize("seed", range(50))
def test_a_healthy_lab_logs_routine_lines_and_a_few_harmless_warnings(
    tmp_path: Path, seed: int
) -> None:
    lab = lab_from(tmp_path, "", seed=seed)
    assert_only_harmless_warnings(lab)
    names = {item.name for item in (*lab.rack.hosts, *lab.rack.containers)}
    routine = {line.subject for line in lab.history.logs if line.level == "info"}
    assert routine == names


def test_every_harmless_warning_is_used(tmp_path: Path) -> None:
    seen = {
        (line.source, line.message)
        for seed in range(50)
        for line in lab_from(tmp_path, "", seed=seed).search_logs(text="warning").lines
    }
    for source, text in HARMLESS_HOST_WARNINGS:
        assert any(s == source and re.fullmatch(text, message) for s, message in seen), text
    for text in HARMLESS_CONTAINER_WARNINGS:
        assert any(re.fullmatch(text, message) for _source, message in seen), text


@pytest.mark.parametrize("scenario", SCENARIO_FILES, ids=lambda entry: entry.name)
def test_the_harmless_warnings_are_the_same_with_and_without_a_fault(scenario: Traversable) -> None:
    # So a warning, or its absence, says nothing about whether there is a Fault.
    loaded = load_scenario(scenario)
    healthy = SimulatedLab(loaded.model_copy(update={"faults": ()}))
    assert_only_harmless_warnings(healthy)
    assert set(healthy.history.logs) <= set(SimulatedLab(loaded).history.logs)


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


# --- What the Fault types share ---------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_a_decline_starts_with_the_first_draw_and_ends_at_the_lab_clock(seed: int) -> None:
    timeline = Timeline.ending_at(LAB_CLOCK)
    decline = Decline.draw(random.Random(seed), timeline)
    # The first draw: drawing the onset later would change every Fault's symptoms.
    expected = LAB_CLOCK - timedelta(hours=random.Random(seed).uniform(8, 12))
    assert decline.onset == expected
    assert list(decline.progress) == sorted(decline.progress)
    assert (decline.progress[0], decline.progress[-1]) == (0, 1)
    for at, progress in zip(timeline.samples, decline.progress, strict=True):
        assert (progress > 0) == (at > decline.onset)
    assert timedelta(0) <= LAB_CLOCK - decline.time_at(1) < timedelta(seconds=2)
    assert abs(decline.time_at(0) - decline.onset) < timedelta(seconds=1)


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
