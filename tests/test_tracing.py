"""One trace for an Investigation, from the agent through every tool call in the Desk."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import anyio
import httpx2
import pytest
from mcp import Client
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, format_span_id, format_trace_id

from ops_desk import logs, tracing
from ops_desk.desk import __main__ as desk_main
from ops_desk.desk.access_tokens import AuthKitTokenVerifier
from ops_desk.lab.models import Host
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall.claude import ClaudeModel
from ops_desk.oncall.config import AgentConfig
from ops_desk.oncall.desk_client import ToolOutcome, connect_to_desk
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.investigate import investigate
from ops_desk.oncall.model import ModelTurn
from ops_desk.oncall.records import TokenUsage
from tests.fake_collector import running_collector, values
from tests.helpers import log_lines, running_desk, running_desk_with_auth
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel, asks, concludes
from tests.serving import free_port
from tests.test_oncall_claude import FAKE_KEY, client_answering, message, text
from tests.test_oncall_cli import oncall, use_script
from tests.test_oncall_investigate import IncidentOnlyDesk

pytestmark = pytest.mark.anyio

SCENARIO = "failing-disk"
TRACE_ID, SPAN_ID = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID}-{SPAN_ID}-01"
OTHER_TRACEPARENT = f"00-{'a' * 32}-{'b' * 16}-01"


def failing_disk() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / f"{SCENARIO}.yaml"))


@pytest.fixture
def spans() -> InMemorySpanExporter:
    """Turns tracing on, for the agent and the Desk alike, and keeps every span."""
    exporter = InMemorySpanExporter()
    tracing.start("test", SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    async with running_desk(failing_disk()) as url:
        yield url


def said(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def ids(span: ReadableSpan) -> tuple[str, str]:
    assert span.context is not None
    return format_trace_id(span.context.trace_id), format_span_id(span.context.span_id)


def parent_id(span: ReadableSpan) -> str | None:
    return format_span_id(span.parent.span_id) if span.parent else None


def named(exporter: InMemorySpanExporter, start: str) -> list[ReadableSpan]:
    return [span for span in exporter.get_finished_spans() if span.name.startswith(start)]


# --- The trace ---------------------------------------------------------------------------------


@pytest.mark.parametrize("auth", [False, True])
async def test_one_trace_from_the_investigation_to_each_tool_call_in_the_desk(
    auth: bool,
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    arguments = ("--incident", "INC-1", "--log-level", "info")
    if auth:
        async with running_desk_with_auth(failing_disk()) as (url, issuer):
            monkeypatch.setenv("ONCALL_DESK_TOKEN", issuer.token())
            assert await oncall("--desk", url, *arguments) == 0
    else:
        async with running_desk(failing_disk()) as url:
            assert await oncall("--desk", url, *arguments) == 0

    everything = spans.get_finished_spans()
    # Three model calls and six tool calls, each of those on both sides. The MCP and
    # Anthropic SDKs add none of their own.
    assert len(everything) == 1 + 3 + 6 + 6
    ((trace_id, root_id),) = [ids(span) for span in named(spans, "invoke_agent oncall")]
    assert {ids(span)[0] for span in everything} == {trace_id}
    (root,) = [span for span in everything if span.parent is None]
    assert ids(root)[1] == root_id

    tools = named(spans, "tools/call ")
    in_agent = {ids(span)[1]: span for span in tools if span.kind is SpanKind.CLIENT}
    in_desk = [span for span in tools if span.kind is SpanKind.SERVER]
    assert {parent_id(span) for span in [*in_agent.values(), *named(spans, "chat ")]} == {root_id}
    # Each tool call in the Desk is inside its own call in the agent.
    assert {parent_id(span) for span in in_desk} == set(in_agent)
    for span in in_desk:
        assert span.name == in_agent[str(parent_id(span))].name

    # Every line about the Investigation has the trace's ID, on both sides.
    lines = log_lines(capsys.readouterr().err)
    about_it = [line for line in lines if line["event"] in ("tool call", "investigation finished")]
    assert len(about_it) == 6 + 6 + 1
    assert {line["trace_id"] for line in about_it} == {trace_id}
    requests = [line for line in lines if line["event"] == "request"]
    assert len([line for line in requests if line["trace_id"] == trace_id]) == 6
    # The rest connected and listed the tools, before there was an Investigation.
    assert all(line["trace_id"] for line in requests)


async def test_spans_say_what_happened_and_what_it_cost(
    desk_url: str, spans: InMemorySpanExporter
) -> None:
    async with connect_to_desk(desk_url) as desk:
        await investigate(None, desk, ScriptedModel(SAMPLE_SCRIPT), AgentConfig())
    (root,) = named(spans, "invoke_agent")
    cost = said(root).pop("ops_desk.cost_usd")
    assert round(cost, 4) == 0.0428
    assert said(root) == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "oncall",
        "gen_ai.request.model": "claude-sonnet-5-5",
        "gen_ai.usage.input_tokens": 25_309,
        "gen_ai.usage.cache_read.input_tokens": 13_400,
        "gen_ai.usage.cache_write.input_tokens": 11_900,
        "gen_ai.usage.output_tokens": 1_170,
        "ops_desk.cost_usd": cost,
        "ops_desk.incident.id": "INC-1",
        "ops_desk.outcome": "finding",
        "ops_desk.tool_calls": 6,
    }
    turns = named(spans, "chat claude-sonnet-5-5")
    assert [said(turn)["gen_ai.usage.output_tokens"] for turn in turns] == [310, 240, 620]
    assert sum(said(turn)["ops_desk.cost_usd"] for turn in turns) == pytest.approx(cost)  # pyright: ignore[reportUnknownMemberType]
    assert said(turns[0])["gen_ai.provider.name"] == "anthropic"
    for span in named(spans, "tools/call get_incident"):
        assert said(span) == {
            "mcp.method.name": "tools/call",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "get_incident",
            "ops_desk.outcome": "ok",
        }
    for span in spans.get_finished_spans():
        assert set(said(span)) <= tracing.ATTRIBUTES
        assert span.status.status_code is StatusCode.UNSET


async def test_an_unknown_cost_is_left_out_and_a_free_turn_costs_nothing(
    desk_url: str, spans: InMemorySpanExporter
) -> None:
    async with connect_to_desk(desk_url) as desk:
        await investigate(None, desk, ScriptedModel([concludes()], "claude-next"), AgentConfig())
        refused = ModelTurn("", TokenUsage(output=1), cut_short="the model refused", billed=False)
        await investigate(None, desk, ScriptedModel([refused]), AgentConfig())
    unknown, free = named(spans, "chat")
    assert "ops_desk.cost_usd" not in said(unknown)
    assert said(free)["ops_desk.cost_usd"] == 0
    assert (said(free)["ops_desk.outcome"], said(free)["error.type"]) == ("cut_short", "cut_short")
    first, second = named(spans, "invoke_agent")
    assert "ops_desk.cost_usd" not in said(first)
    # Two Investigations, two traces.
    assert ids(first)[0] != ids(second)[0]


async def test_failures_have_a_type_and_nothing_else(spans: InMemorySpanExporter) -> None:
    class CrashingLab(SimulatedLab):
        def get_host(self, name: str) -> Host:
            raise RuntimeError("postgresql://desk:hunter2@db.example")

    script = [
        asks(("get_host", {"name": "pve-1"}), ("get_container", {"name": "hunter2"})),
        asks(("hunter2", {})),
        InvestigationStoppedError("hunter2"),
    ]
    lab = CrashingLab(load_scenario(SCENARIOS / f"{SCENARIO}.yaml"))
    async with running_desk(lab) as url, connect_to_desk(url) as desk:
        assert (await investigate(None, desk, ScriptedModel(script), AgentConfig())).failure

    def ending(name: str, kind: SpanKind) -> tuple[Any, Any, StatusCode]:
        (span,) = [span for span in named(spans, name) if span.kind is kind]
        attributes = said(span)
        return attributes["ops_desk.outcome"], attributes["error.type"], span.status.status_code

    error = StatusCode.ERROR
    crash, mistake = "tools/call get_host", "tools/call get_container"
    assert ending(crash, SpanKind.SERVER) == ("crash", "RuntimeError", error)
    assert ending(crash, SpanKind.CLIENT) == ("tool_error", "tool_error", error)
    # The caller's mistake isn't the Desk's failure.
    assert ending(mistake, SpanKind.SERVER) == ("caller_error", "NotModeledError", StatusCode.UNSET)
    assert ending("tools/call (unknown)", SpanKind.CLIENT) == ("tool_error", "tool_error", error)
    assert ending("invoke_agent", SpanKind.INTERNAL) == ("no_finding", "no_finding", error)
    stopped = said(named(spans, "chat")[-1])
    assert (stopped["ops_desk.outcome"], stopped["error.type"]) == (
        "stopped",
        "InvestigationStoppedError",
    )
    for span in spans.get_finished_spans():
        assert (span.events, span.links, span.status.description) == ((), (), None)
        assert "hunter2" not in span.to_json()


async def test_an_interrupted_investigation_still_has_its_spans(
    spans: InMemorySpanExporter,
) -> None:
    reached = asyncio.Event()

    class SlowDesk(IncidentOnlyDesk):
        async def after_the_incident(self) -> ToolOutcome:
            reached.set()
            await asyncio.sleep(60)
            raise AssertionError

    model = ScriptedModel([asks(("list_hosts", {}))])
    task = asyncio.create_task(investigate(None, SlowDesk(), model, AgentConfig()))
    await reached.wait()
    task.cancel()
    assert (await task).failure
    assert said(named(spans, "tools/call")[-1])["ops_desk.outcome"] == "interrupted"
    assert said(named(spans, "invoke_agent")[0])["ops_desk.outcome"] == "no_finding"


@pytest.mark.parametrize(
    ("ends_with", "outcome"),
    [
        (InvestigationStoppedError("gone"), "not_started"),
        (RuntimeError("a bug"), "crash"),
        (asyncio.CancelledError(), "interrupted"),
    ],
)
async def test_only_a_missing_incident_is_called_not_started(
    ends_with: BaseException, outcome: str, spans: InMemorySpanExporter
) -> None:
    class BrokenDesk(IncidentOnlyDesk):
        async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
            raise ends_with

    with pytest.raises(BaseException):  # noqa: B017 - a different one each time
        await investigate(None, BrokenDesk(), ScriptedModel([]), AgentConfig())
    assert said(named(spans, "invoke_agent")[0])["ops_desk.outcome"] == outcome


async def test_a_crash_after_the_incident_was_read_is_a_crash(spans: InMemorySpanExporter) -> None:
    model = ScriptedModel([RuntimeError("a bug")])
    with pytest.raises(RuntimeError):
        await investigate(None, IncidentOnlyDesk(), model, AgentConfig())
    assert said(named(spans, "invoke_agent")[0])["ops_desk.outcome"] == "crash"


async def test_an_incident_id_that_could_be_anything_is_left_out(
    spans: InMemorySpanExporter,
) -> None:
    class OtherDesk(IncidentOnlyDesk):
        async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
            incident = '{"id": "hunter2", "summary": "s", "fired_at": "2026-12-01T01:30:00Z"}'
            return ToolOutcome(incident, is_error=False)

    await investigate(None, OtherDesk(), ScriptedModel([concludes()]), AgentConfig())
    assert "ops_desk.incident.id" not in said(named(spans, "invoke_agent")[0])


async def test_anthropic_gets_no_trace_ids(spans: InMemorySpanExporter) -> None:
    sent: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=message(text("hello")))

    async with ClaudeModel("claude-sonnet-5-5", FAKE_KEY, client_answering(answer)) as model:
        with tracing.span("x", SpanKind.INTERNAL):
            await model.start(system="s", tools=(), output_schema={}).send(text="hi")
    assert "traceparent" not in sent[0].headers
    assert len(spans.get_finished_spans()) == 1


# --- What a caller sends ----------------------------------------------------------------------------


async def call_list_hosts(url: str, *, header: str | None = None, **meta: object) -> None:
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "list_hosts", "arguments": {}, "_meta": meta},
    }
    headers = {"Accept": "application/json, text/event-stream"}
    if header is not None:
        headers["traceparent"] = header
    async with httpx2.AsyncClient() as client:
        response = await client.post(url, json=message, headers=headers)
    assert response.status_code == 200
    assert "result" in response.json()


@pytest.mark.parametrize(
    ("header", "meta"),
    [
        (TRACEPARENT, None),
        (None, TRACEPARENT),
        # The message's own, which is what the convention for MCP says.
        (OTHER_TRACEPARENT, TRACEPARENT),
        # The caller's flag has no say, one way or the other.
        (TRACEPARENT.removesuffix("01") + "00", None),
    ],
)
async def test_a_tool_call_has_one_parent_whoever_the_caller_is(
    header: str | None, meta: str | None, desk_url: str, spans: InMemorySpanExporter
) -> None:
    await call_list_hosts(desk_url, header=header, **({"traceparent": meta} if meta else {}))
    (span,) = spans.get_finished_spans()
    assert (ids(span)[0], parent_id(span)) == (TRACE_ID, SPAN_ID)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "junk",
        TRACEPARENT.upper(),
        f"{TRACEPARENT}\n",
        f"{TRACEPARENT}-more",
        TRACEPARENT.replace("00-", "ff-", 1),
        f"00-{'0' * 32}-{SPAN_ID}-01",
        f"00-{TRACE_ID}-{'0' * 16}-01",
        "x" * 5000,
        # Digits, but not ASCII ones.
        TRACEPARENT.replace("4", "\u0664"),
        None,
        7,
        [TRACEPARENT],
        {"traceparent": TRACEPARENT},
    ],
)
async def test_a_malformed_parent_is_ignored(
    value: object, desk_url: str, spans: InMemorySpanExporter
) -> None:
    assert tracing.read_traceparent(value) is None
    await call_list_hosts(desk_url, traceparent=value)
    (span,) = spans.get_finished_spans()
    assert span.parent is None
    assert ids(span)[0] != TRACE_ID


async def test_nothing_else_a_caller_sends_with_it_gets_into_a_span(
    desk_url: str, spans: InMemorySpanExporter, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO)
    extra = {"tracestate": "vendor=hunter2", "baggage": "user=hunter2"}
    await call_list_hosts(desk_url, traceparent=TRACEPARENT, **extra)
    await call_list_hosts(desk_url, traceparent=TRACEPARENT, tracestate="hunter2" * 200)
    for span in spans.get_finished_spans():
        assert span.context is not None
        assert not span.context.trace_state
        assert "hunter2" not in span.to_json()
    assert "hunter2" not in capsys.readouterr().err


async def test_two_headers_are_as_good_as_none(desk_url: str, spans: InMemorySpanExporter) -> None:
    async with httpx2.AsyncClient() as client:
        await client.post(
            desk_url,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_hosts"},
            },
            headers=[
                ("Accept", "application/json, text/event-stream"),
                ("traceparent", TRACEPARENT),
                ("traceparent", OTHER_TRACEPARENT),
            ],
        )
    (span,) = spans.get_finished_spans()
    assert span.parent is None


async def test_a_stranger_cannot_cause_a_span(
    spans: InMemorySpanExporter, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO)
    async with running_desk_with_auth(failing_disk()) as (url, issuer):
        tokens = [None, "junk", issuer.token(scope="openid"), issuer.token(sub="user_stranger")]
        async with httpx2.AsyncClient() as client:
            for token in tokens:
                headers = {"traceparent": TRACEPARENT}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
                response = await client.post(url, json=message, headers=headers)
                assert response.status_code in (401, 403)
    assert spans.get_finished_spans() == ()
    # The refusals can still be found by the caller's ID.
    refusals = [line for line in log_lines(capsys.readouterr().err) if line["event"] == "request"]
    assert [line["trace_id"] for line in refusals] == [TRACE_ID] * len(tokens)


@pytest.mark.parametrize("header", [TRACEPARENT, None])
async def test_the_servers_own_line_about_a_crash_has_the_id_too(
    header: str | None,
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def crash(*_: object) -> None:
        raise RuntimeError

    monkeypatch.setattr(AuthKitTokenVerifier, "verify_token", crash)
    logs.configure("desk", logging.INFO)
    async with running_desk_with_auth(failing_disk()) as (url, _), httpx2.AsyncClient() as client:
        headers = {"Authorization": "Bearer x"} | ({"traceparent": header} if header else {})
        for _ in range(3):
            assert (await client.post(url, json={}, headers=headers)).status_code == 500
        await client.get(url.replace("/mcp", "/nowhere"))
    lines = [line for line in log_lines(capsys.readouterr().err) if "trace_id" in line]
    crashes = [line for line in lines if str(line["event"]).startswith("Exception in ASGI")]
    *crashed, unrelated = [line for line in lines if line["event"] == "request"]
    assert len(crashes) == 3
    assert [line["trace_id"] for line in crashes] == [line["trace_id"] for line in crashed]
    assert len({line["trace_id"] for line in crashes}) == (1 if header else 3)
    # The ID left for the server's line doesn't get into the next request.
    assert unrelated["trace_id"] not in {line["trace_id"] for line in crashes}


# --- On and off ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("environment", "endpoint"),
    [
        ({}, ""),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": " "}, ""),
        (
            {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.example/"},
            "https://otlp.example/v1/traces",
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.example",
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://traces.example/here",
            },
            "https://traces.example/here",
        ),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": "https://a.example", "OTEL_SDK_DISABLED": "true"}, ""),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": "https://a.example", "OTEL_TRACES_EXPORTER": "none"}, ""),
    ],
)
def test_the_endpoint_is_opentelemetrys_own_setting(
    environment: dict[str, str], endpoint: str
) -> None:
    assert tracing.endpoint_from(environment) == endpoint


def test_without_an_endpoint_there_is_nothing_to_pay_for() -> None:
    # In a process of its own, because the tests import the SDK themselves.
    source = """
import logging, sys, threading
from ops_desk import logs, tracing
from ops_desk.desk import __main__
from ops_desk.oncall import cli
logs.configure("desk", logging.DEBUG)
tracing.configure("desk", scenario="base")
with tracing.span("x", None) as span:
    span.set("ops_desk.outcome", "ok")
    span.fail("x")
assert not tracing.is_on() and tracing.traceparent() is None
heavy = ("opentelemetry.sdk", "opentelemetry.exporter", "requests")
print([name for name in sys.modules if name.startswith(heavy)], threading.active_count())
"""
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True, check=True
    )
    assert (result.stdout, result.stderr) == ("[] 1\n", "")


async def test_when_off_the_desk_gets_no_trace_ids(
    desk_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO)
    async with connect_to_desk(desk_url) as desk:
        await investigate(None, desk, ScriptedModel([concludes()]), AgentConfig())
    assert all("trace_id" not in line for line in log_lines(capsys.readouterr().err))


def test_an_open_desk_makes_no_spans(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    was_on: list[bool] = []

    def run(*_: object, **__: object) -> None:
        was_on.append(tracing.is_on())

    monkeypatch.setattr(desk_main.uvicorn, "run", run)
    desk_main.main(["--host", "0.0.0.0", "--auth", "off"])
    desk_main.main(["--auth", "off", "--allowed-hosts", "desk.example"])
    desk_main.main([])
    assert was_on == [False, False, True]
    lines = log_lines(capsys.readouterr().err)
    assert [line["tracing"] for line in lines if line["event"] == "desk starting"] == [
        "off",
        "off",
        "on",
    ]
    assert [line["reason"] for line in lines if line["event"] == "tracing not started"] == [
        "anyone can use this desk"
    ] * 2


def test_settings_that_make_no_sense_only_turn_it_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    logs.configure("oncall", logging.WARNING)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "hunter2")
    tracing.configure("oncall")
    assert not tracing.is_on()
    captured = capsys.readouterr().err
    assert "hunter2" not in captured
    assert [line["event"] for line in log_lines(captured)] == ["tracing not started"]


# --- Sending them ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["silent", "refuses", "unauthorized", "no such scheme"])
async def test_a_broken_backend_changes_nothing_and_holds_nothing_up(
    backend: str,
    desk_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    # A newline can't be sent, and the HTTP library's error quotes the value.
    header = "hunter2\n1" if backend == "no such scheme" else "hunter2"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", f"x-key={header}")
    monkeypatch.setattr(tracing, "FLUSH_TIMEOUT_SECONDS", 0.5)
    with running_collector() as collector, socket.create_server(("127.0.0.1", 0)) as silent:
        collector.status = 401
        endpoint = {
            # Connects, but never answers.
            "silent": f"http://127.0.0.1:{silent.getsockname()[1]}",
            "refuses": f"http://127.0.0.1:{free_port()}",
            "unauthorized": collector.url,
            "no such scheme": "127.0.0.1",
        }[backend]
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint)
        for script, code in ((SAMPLE_SCRIPT, 0), ([InvestigationStoppedError("gone")], 1)):
            use_script(monkeypatch, ScriptedModel(script))
            started = time.monotonic()
            assert await oncall("--desk", desk_url) == code
            assert time.monotonic() - started < 5
            captured = capsys.readouterr()
            assert captured.out.startswith("Incident INC-1")
            assert captured.out.endswith(" s\n")
            assert "hunter2" not in captured.err
            # What there is to say about it is JSON, like everything else.
            log_lines(captured.err)


def test_ctrl_c_while_sending_keeps_the_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    class Interrupted:
        def __init__(self, **_: object) -> None: ...
        def start(self) -> None: ...
        def join(self, _: float) -> None:
            raise KeyboardInterrupt

    tracing.start("test", SimpleSpanProcessor(InMemorySpanExporter()))
    monkeypatch.setattr(tracing.threading, "Thread", Interrupted)
    with pytest.raises(SystemExit) as stopped, tracing.flushed_at_the_end():
        raise SystemExit(1)
    assert stopped.value.code == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
async def test_sigterm_sends_the_last_spans() -> None:
    # Fly sends it each time the machine scales to zero.
    port = free_port()
    with running_collector() as collector:
        process = subprocess.Popen(
            [sys.executable, "-m", "ops_desk.desk", "--port", str(port), "--scenario", SCENARIO],
            env=os.environ
            | {
                "OTEL_EXPORTER_OTLP_ENDPOINT": collector.url,
                "OTEL_EXPORTER_OTLP_HEADERS": "x-honeycomb-team=a-key",
                # None of this may end up in the resource.
                "OTEL_RESOURCE_ATTRIBUTES": "secret=hunter2",
            },
            stderr=subprocess.PIPE,
        )
        try:
            url = f"http://127.0.0.1:{port}/mcp"
            with anyio.fail_after(20):
                while True:
                    try:
                        async with Client(url) as client:
                            await client.call_tool("list_hosts", {})
                        break
                    except Exception:
                        assert process.poll() is None
                        await anyio.sleep(0.05)
            # Well before the next batch would have gone out.
            assert collector.requests == []
            process.send_signal(signal.SIGTERM)
            await anyio.to_thread.run_sync(process.communicate)
        finally:
            process.kill()
        (span,) = collector.spans("desk")
        assert span.name == "tools/call list_hosts"
        assert collector.headers[0]["x-honeycomb-team"] == "a-key"
        ((resource,),) = [request.resource_spans for request in collector.requests]
        assert set(values(resource.resource.attributes)) == {
            "service.name",
            "service.namespace",
            "service.version",
            "telemetry.sdk.language",
            "telemetry.sdk.name",
            "telemetry.sdk.version",
            "ops_desk.scenario",
        }


# The real command, with a scripted model. On Ctrl-C it's the model that presses it.
AGENT = """
import asyncio, os, signal, sys
from ops_desk import tracing
from ops_desk.oncall import cli
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel

class Model(ScriptedModel):
    async def __aenter__(self):
        return self
    async def __aexit__(self, *_):
        pass
    async def send(self, **given):
        if os.environ["TEST_HOW"] == "ctrl-c" and len(self.sent) == 1:
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(60)
        return await super().send(**given)

tracing.FLUSH_TIMEOUT_SECONDS = float(os.environ["TEST_LIMIT"])
cli.ClaudeModel = lambda *_, **__: Model(SAMPLE_SCRIPT)
cli.main(sys.argv[1:])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(
    ("how", "code", "outcome"), [("normal", 0, "finding"), ("ctrl-c", 1, "no_finding")]
)
async def test_the_agent_sends_its_spans_before_it_exits(
    how: str, code: int, outcome: str, desk_url: str
) -> None:
    with running_collector() as collector:
        result = await run_agent(desk_url, collector.url, how, limit=3)
        assert result.returncode == code, result.stderr
        assert result.stdout.startswith("Incident INC-1")
        (root,) = [span for span in collector.spans("oncall") if not span.parent_span_id]
        assert values(root.attributes)["ops_desk.outcome"] == outcome


async def test_the_agent_exits_even_if_the_backend_never_answers(desk_url: str) -> None:
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        started = time.monotonic()
        result = await run_agent(desk_url, url, "normal", limit=0.2)
        # The exporter's own limit is 10 s, and the SDK's is 30 s.
        assert time.monotonic() - started < 8
    assert result.returncode == 0
    assert result.stdout.startswith("Incident INC-1")
    assert [line["event"] for line in log_lines(result.stderr)] == ["last spans not sent in time"]


async def run_agent(
    desk_url: str, endpoint: str, how: str, limit: float
) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).parents[1]
    environment = os.environ | {
        "OTEL_EXPORTER_OTLP_ENDPOINT": endpoint,
        "ANTHROPIC_API_KEY": FAKE_KEY,
        "PYTHONPATH": str(root),
        "TEST_HOW": how,
        "TEST_LIMIT": str(limit),
    }

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", AGENT, "--desk", desk_url],
            capture_output=True,
            text=True,
            env=environment,
            cwd=root,
            check=False,
            timeout=30,
        )

    return await anyio.to_thread.run_sync(run)
