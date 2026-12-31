"""Integration: the metric, log and Incident tools through a real MCP client."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.types import CallToolResult, Tool

from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.lab.telemetry import CONTAINER_METRICS, GPU_METRICS, HOST_METRICS
from tests.helpers import SCENARIO_FILES, error_text, running_desk

pytestmark = pytest.mark.anyio

type Call = tuple[str, dict[str, Any]]


@pytest.fixture
async def client() -> AsyncIterator[Client]:
    """A client of the Desk on the failing-disk Scenario."""
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk(lab) as url, Client(url) as connected:
        yield connected


def content(result: CallToolResult) -> dict[str, Any]:
    assert result.is_error is False, result.content
    assert result.structured_content is not None
    return result.structured_content


async def test_get_metric_series_returns_one_window_of_one_metric(client: Client) -> None:
    window = {"start": "2026-12-01T01:30:00Z", "end": "2026-12-01T02:00:00Z"}
    result = await client.call_tool(
        "get_metric_series", {"subject": "pve-3", "metric": "disk_io_latency_ms", **window}
    )
    series = content(result)
    points = series.pop("points")
    assert series == {
        "subject": "pve-3",
        "metric": "disk_io_latency_ms",
        "unit": "milliseconds",
        **window,
    }
    assert [point["at"] for point in points] == [window["start"], window["end"]]
    assert all(point["value"] > 200 for point in points)


async def test_get_metric_series_serves_containers(client: Client) -> None:
    result = await client.call_tool(
        "get_metric_series", {"subject": "database", "metric": "io_wait_percent"}
    )
    assert len(content(result)["points"]) == 49


async def test_search_logs_filters_by_subject_window_and_text(client: Client) -> None:
    result = await client.call_tool(
        "search_logs", {"subject": "pve-3", "text": "i/o error", "start": "2026-12-01T01:00:00Z"}
    )
    lines = content(result)["lines"]
    assert lines
    assert {(line["subject"], line["source"], line["level"]) for line in lines} == {
        ("pve-3", "kernel", "error")
    }
    assert all(line["at"] >= "2026-12-01T01:00:00Z" for line in lines)


async def test_search_logs_with_no_match_is_empty_not_an_error(client: Client) -> None:
    result = await client.call_tool("search_logs", {"subject": "pve-1", "text": "I/O error"})
    assert content(result)["lines"] == []


async def test_get_incident_returns_the_alert(client: Client) -> None:
    result = await client.call_tool("get_incident", {})
    assert content(result) == {
        "id": "INC-1",
        "summary": "pve-3 disk I/O latency above 200 ms",
        "fired_at": "2026-12-01T01:30:00Z",
        "subject": "pve-3",
    }


CPU = {"subject": "pve-1", "metric": "cpu_usage_percent"}
# Each with every fragment its message must have. A lookup by name also lists
# the names that would have worked, so the caller can correct itself.
FAILING_CALLS: list[tuple[str, dict[str, Any], tuple[str, ...]]] = [
    ("get_metric_series", {**CPU, "subject": "pve-9"}, ("'pve-9' is not modeled",)),
    ("get_metric_series", {**CPU, "metric": "uptime"}, ("metric 'uptime' is not modeled",)),
    (
        "get_metric_series",
        {**CPU, "metric": "gpu_clock_mhz"},
        ("metric 'gpu_clock_mhz' is not modeled for 'pve-1'",),
    ),
    ("get_metric_series", {**CPU, "end": "2026-12-01T03:00:01Z"}, ("after the Lab clock",)),
    (
        "get_metric_series",
        {**CPU, "start": "2026-11-01T00:00:00Z"},
        ("before the history begins",),
    ),
    (
        "get_metric_series",
        {**CPU, "start": "2026-12-01T02:50:00Z", "end": "2026-12-01T02:55:00Z"},
        ("no sample",),
    ),
    ("get_metric_series", {**CPU, "end": "2026-12-01T02:00:00"}, ("timezone",)),
    ("search_logs", {"subject": "pve-9"}, ("'pve-9' is not modeled",)),
    ("search_logs", {"end": "2026-12-01T03:00:01Z"}, ("after the Lab clock",)),
    (
        "search_logs",
        {"start": "2026-12-01T02:00:00Z", "end": "2026-12-01T01:00:00Z"},
        ("after it ends",),
    ),
    ("get_incident", {"incident_id": "INC-9"}, ("no Incident has the id 'INC-9'",)),
    ("get_host", {"name": "pve-9"}, ("host 'pve-9' is not modeled", "gpu-1, nas-1, pve-1")),
    ("get_container", {"name": "wiki"}, ("container 'wiki' is not modeled", "alerts, auth")),
    ("get_gpu_status", {"host": "pve-9"}, ("host 'pve-9' is not modeled", "gpu-1, nas-1")),
    # A modeled host with no GPU: a different mistake, so a different message.
    ("get_gpu_status", {"host": "nas-1"}, ("no GPU is modeled on host 'nas-1'", "gpu-1")),
]


@pytest.mark.parametrize(("tool", "arguments", "fragments"), FAILING_CALLS)
async def test_the_reason_for_an_error_reaches_the_client(
    client: Client, tool: str, arguments: dict[str, Any], fragments: tuple[str, ...]
) -> None:
    # The SDK hides the text of any exception but its own ToolError.
    message = error_text(await client.call_tool(tool, arguments))
    for fragment in fragments:
        assert fragment in message


# --- Every tool, every Scenario ---------------------------------------------


def _answered_calls(lab: SimulatedLab) -> list[Call]:
    """Every tool, with every subject, metric and Incident it can answer for."""
    calls: list[Call] = [("list_hosts", {}), ("list_containers", {}), ("search_logs", {})]
    with_gpu = {gpu.host for gpu in lab.rack.gpus}
    calls += [("get_host", {"name": host.name}) for host in lab.rack.hosts]
    calls += [("get_gpu_status", {"host": host}) for host in sorted(with_gpu)]
    calls += [("get_container", {"name": container.name}) for container in lab.rack.containers]
    subjects = [
        (host.name, [*HOST_METRICS, *(GPU_METRICS if host.name in with_gpu else ())])
        for host in lab.rack.hosts
    ]
    subjects += [(container.name, [*CONTAINER_METRICS]) for container in lab.rack.containers]
    for subject, metrics in subjects:
        calls.append(("search_logs", {"subject": subject}))
        calls += [("get_metric_series", {"subject": subject, "metric": m}) for m in metrics]
    incidents = lab.scenario.incidents
    calls += [("get_incident", {"incident_id": incident.id}) for incident in incidents]
    if len(incidents) == 1:
        calls.append(("get_incident", {}))
    return calls


def _refused_calls(lab: SimulatedLab, tools: list[Tool]) -> list[Call]:
    """Calls that must fail: unknown names, windows outside the history and bad arguments."""
    calls: list[Call] = [(tool, arguments) for tool, arguments, _fragments in FAILING_CALLS]
    with_gpu = {gpu.host for gpu in lab.rack.gpus}
    for host in lab.rack.hosts:
        if host.name not in with_gpu:
            calls.append(("get_gpu_status", {"host": host.name}))
            calls += [
                ("get_metric_series", {"subject": host.name, "metric": m}) for m in GPU_METRICS
            ]
    if len(lab.scenario.incidents) != 1:
        calls.append(("get_incident", {}))
    # From the served schemas, so a new tool or argument can't be missed.
    for tool in tools:
        required: list[str] = tool.input_schema.get("required", [])
        valid = dict.fromkeys(required, "x")
        calls.append((tool.name, {**valid, "no_such_argument": "x"}))
        calls += [
            (tool.name, {other: "x" for other in required if other != missing})
            for missing in required
        ]
        # No tool takes an object, so this is the wrong type for every argument.
        calls += [
            (tool.name, {**valid, argument: {"wrong": "type"}})
            for argument in tool.input_schema["properties"]
        ]
    return calls


def _words(text: str) -> str:
    """Lower case with single spaces, so failing-disk, failing_disk and "Failing disk" match."""
    return f" {re.sub(r'[^a-z0-9]+', ' ', text.lower())} "


def _leaks(text: str, lab: SimulatedLab) -> list[str]:
    # Whole words only: every JSON schema has "default" in it, and a GPU's
    # limit is served as `throttle_temperature_c`. "Throttled" alone already
    # says what is wrong with the GPU.
    words = ["fault", "faults", "throttled", "throttling"]
    names = [*KNOWN_FAULT_TYPES]
    # "base" gives nothing away, and it is in every fqdn (pve-1.base.example).
    if lab.scenario.name != "base":
        names.append(lab.scenario.name)
    found = [secret for secret in (*words, *names) if _words(secret) in _words(text)]
    # Names run together too, as in the class name FailingDisk. Not the single
    # words: "fault" is inside "default".
    squashed = _words(text).replace(" ", "")
    found += [
        name for name in names if name not in found and _words(name).replace(" ", "") in squashed
    ]
    return found


@pytest.mark.parametrize("scenario", SCENARIO_FILES, ids=lambda entry: entry.name)
async def test_no_response_reveals_the_fault_and_every_response_repeats(
    scenario: Traversable,
) -> None:
    # Only the grader knows the Fault. The Scenario's name counts too, since it
    # may name the Fault. ADR-0003: the Lab clock is frozen, so answers repeat.
    lab = SimulatedLab(load_scenario(scenario))
    async with running_desk(lab) as url, Client(url) as client:
        listing = await client.list_tools()
        answered, refused = _answered_calls(lab), _refused_calls(lab, listing.tools)
        calls = [*answered, *refused]
        results = [await client.call_tool(tool, arguments) for tool, arguments in calls]
        failed = [call for call, result in zip(calls, results, strict=True) if result.is_error]
        assert failed == refused

        first = [result.model_dump_json() for result in results]
        second = [(await client.call_tool(tool, args)).model_dump_json() for tool, args in calls]
        instructions = client.instructions or ""

    assert first == second
    for text in (listing.model_dump_json(), instructions):
        assert _leaks(text, lab) == []
    for call, text in zip(calls, first, strict=True):
        assert _leaks(text, lab) == [], call


async def test_a_scenario_with_no_faults_serves_every_tool() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "false-alarm.yaml"))
    assert lab.scenario.faults == ()
    async with running_desk(lab) as url, Client(url) as client:
        listing = await client.list_tools()
        answered = {
            tool
            for tool, arguments in _answered_calls(lab)
            if not (await client.call_tool(tool, arguments)).is_error
        }
    # A new tool must be added to _answered_calls, or this fails.
    assert answered == {tool.name for tool in listing.tools}


async def test_the_gpu_tools_show_the_symptoms_and_agree() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "throttled-gpu.yaml"))
    async with running_desk(lab) as url, Client(url) as client:
        (gpu,) = content(await client.call_tool("get_gpu_status", {"host": "gpu-1"}))["result"]
        last: dict[str, float] = {}
        for metric in GPU_METRICS:
            series = content(
                await client.call_tool("get_metric_series", {"subject": "gpu-1", "metric": metric})
            )
            last[metric] = series["points"][-1]["value"]
    assert gpu["temperature_c"] >= gpu["throttle_temperature_c"] - 2
    assert gpu["clock_mhz"] < gpu["max_clock_mhz"] * 0.7
    assert gpu["utilization_percent"] > 90
    assert last == {
        "gpu_temperature_c": gpu["temperature_c"],
        "gpu_clock_mhz": gpu["clock_mhz"],
        "gpu_utilization_percent": gpu["utilization_percent"],
        "gpu_memory_used_gib": gpu["memory_used_gib"],
    }


async def test_the_tool_list_is_the_same_with_and_without_a_fault(client: Client) -> None:
    healthy = SimulatedLab(load_scenario(SCENARIOS / "base.yaml"))
    async with running_desk(healthy) as url, Client(url) as other:
        assert (await other.list_tools()).tools == (await client.list_tools()).tools


def test_the_missing_incident_error_does_not_name_the_scenario(tmp_path: Path) -> None:
    # The packaged Scenarios with a Fault all have an Incident, so the sweep
    # above never sees this error from one.
    path = tmp_path / "lab.yaml"
    path.write_text(
        "name: failing-disk\nseed: 5\nlab_clock: 2026-12-01T03:00:00Z\n"
        "faults: [{type: failing-disk, target: pve-3}]\n"
    )
    lab = SimulatedLab(load_scenario(path))
    with pytest.raises(LookupError) as raised:
        lab.get_incident()
    assert _leaks(str(raised.value), lab) == []


def test_the_leak_check_can_fail() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    assert _leaks("the Failing Disk on pve-3", lab) == ["failing-disk", "failing-disk"]
    assert _leaks("raised by FailingDisk", lab) == ["failing-disk", "failing-disk"]
    assert _leaks("kernel: GPU throttled", lab) == ["throttled"]
    assert _leaks("an OOM looping container", lab) == ["oom-looping-container"]
    assert _leaks("raised by OomLoopingContainer", lab) == ["oom-looping-container"]
    assert _leaks("the filling_nas_volume job", lab) == ["filling-nas-volume"]
    assert _leaks("FillingNasVolume", lab) == ["filling-nas-volume"]
    assert _leaks('{"default": null, "throttle_temperature_c": 90}', lab) == []
