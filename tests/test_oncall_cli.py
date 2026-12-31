"""`uv run oncall`: the whole command, against a real local Desk."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import io
import os
import signal
import subprocess
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import entry_points
from pathlib import Path

import anyio
import pytest
from anyio.abc import TaskStatus
from anyio.from_thread import start_blocking_portal
from mcp.types import Tool, ToolAnnotations

from ops_desk.desk import investigation_report
from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli
from ops_desk.oncall.claude import ClaudeModel
from ops_desk.oncall.config import MAX_TOOL_CALLS, AgentConfig
from ops_desk.oncall.desk_client import connect_to_desk, read_only_tools
from ops_desk.oncall.desk_login import DeskLogin
from ops_desk.oncall.desk_report import ReportOutcome
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import Model, ModelTurn, ToolReply
from ops_desk.oncall.records import Investigation
from tests.helpers import running_desk
from tests.scripted_model import NOTHING_WRONG, SAMPLE_SCRIPT, ScriptedModel
from tests.test_oncall_claude import FAKE_KEY, TOOL_USE, Api, client_answering, message, text

pytestmark = pytest.mark.anyio

TWO_INCIDENTS = """\
name: two-incidents
seed: 1
lab_clock: 2026-12-01T03:00:00Z
incidents:
  - {id: INC-1, summary: pve-1 is slow, fired_at: 2026-12-01T02:00:00Z, subject: pve-1}
  - {id: INC-2, summary: nas-1 is slow, fired_at: 2026-12-01T02:30:00Z, subject: nas-1}
"""


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk(lab) as url:
        yield url


def use_script(monkeypatch: pytest.MonkeyPatch, model: ScriptedModel) -> None:
    @asynccontextmanager
    async def build(name: str, api_key: str) -> AsyncGenerator[ScriptedModel]:
        model.name = name
        yield model

    monkeypatch.setattr(cli, "ClaudeModel", build)


async def oncall(*argv: str) -> int:
    """Run the command in its own thread, as it starts its own event loop."""

    def call() -> int:
        try:
            cli.main(argv)
        except SystemExit as stopped:
            assert isinstance(stopped.code, int)
            return stopped.code
        return 0

    return await anyio.to_thread.run_sync(call)


def test_oncall_is_an_installed_command() -> None:
    (script,) = entry_points(group="console_scripts", name="oncall")
    assert script.value == "ops_desk.oncall.cli:main"


def test_the_defaults_suit_a_local_desk() -> None:
    args = cli.parse_args([])
    assert args.desk_url == "http://127.0.0.1:8000/mcp"
    assert args.incident_id is None
    assert args.config == AgentConfig(model="claude-sonnet-5-5", max_tool_calls=30)


def test_the_model_and_the_tool_call_limit_are_config() -> None:
    args = cli.parse_args(["--model", "claude-opus-5-5", "--max-tool-calls", "5"])
    assert args.config == AgentConfig(model="claude-opus-5-5", max_tool_calls=5)


@pytest.mark.parametrize("limit", ["1", "-1", "many", "1001"])
def test_a_useless_tool_call_limit_is_refused(limit: str) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.parse_args(["--max-tool-calls", limit])
    assert raised.value.code == 2


def test_the_agent_never_makes_more_tool_calls_than_the_desk_stores() -> None:
    assert MAX_TOOL_CALLS == investigation_report.MAX_TOOL_CALLS
    limit = ["--max-tool-calls", str(MAX_TOOL_CALLS)]
    assert cli.parse_args(limit).config.max_tool_calls == MAX_TOOL_CALLS


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://127.0.0.1:8000/mcp", True),
        ("http://localhost:8000/mcp", True),
        ("http://[::1]:8000/mcp", True),
        ("https://desk.example/mcp", False),
        ("https://localhost.example/mcp", False),
        ("http://192.0.2.1/mcp", False),
    ],
)
async def test_only_a_desk_elsewhere_is_worth_a_line_when_it_stores_nothing(
    url: str,
    local: bool,
    desk_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = cli.report_to_desk

    def to_the_real_desk(
        investigation: Investigation, _: str, login: DeskLogin, on_wait: Callable[[], None]
    ) -> ReportOutcome:
        return report(investigation, desk_url, login, on_wait)

    async def on_the_real_desk(
        args: cli.OncallArgs, model: Model, login: DeskLogin | None, keep: Callable[..., None]
    ) -> Investigation:
        return await investigate(dataclasses.replace(args, desk_url=desk_url), model, None, keep)

    investigate = cli.investigate_on_desk
    monkeypatch.setattr(cli, "report_to_desk", to_the_real_desk)
    monkeypatch.setattr(cli, "investigate_on_desk", on_the_real_desk)
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", url) == 0
    error = capsys.readouterr().err
    assert error.count("oncall: not stored. This Desk doesn't store") == (0 if local else 1)
    if local:
        assert error == ""


async def test_one_command_prints_a_finding_and_time_to_diagnose(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", desk_url, "--incident", "INC-1") == 0
    out = capsys.readouterr().out
    assert "The disk sda in pve-3 is failing." in out
    assert "## Recommended actions\n\n1. Check" in out
    time_to_diagnose = out.split("# Time to diagnose")[1]
    assert "Tool calls:    6" in time_to_diagnose
    assert "Input tokens:  25,309" in time_to_diagnose
    assert "Output tokens: 1,170" in time_to_diagnose
    assert "Cost:          $0.0428" in time_to_diagnose
    assert "Wall time:" in time_to_diagnose


async def test_the_real_adapter_runs_end_to_end_and_never_shows_the_key(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = Api(
        message(TOOL_USE, stop_reason="tool_use"), message(text(NOTHING_WRONG.model_dump_json()))
    )
    http_client = client_answering(api.handle)
    monkeypatch.setattr(cli, "ClaudeModel", functools.partial(ClaudeModel, http_client=http_client))
    assert await oncall("--desk", desk_url) == 0
    captured = capsys.readouterr()
    assert "Nothing is wrong." in captured.out
    assert "198.51.100.11" in api.requests[1]["messages"][2]["content"][0]["content"]
    assert FAKE_KEY not in captured.out + captured.err
    assert http_client.is_closed


async def test_the_record_never_holds_the_key(desk_url: str) -> None:
    api = Api(message(text(NOTHING_WRONG.model_dump_json())))
    model = ClaudeModel("claude-sonnet-5-5", FAKE_KEY, client_answering(api.handle))
    investigation = await cli.investigate_on_desk(cli.parse_args(["--desk", desk_url]), model)
    assert FAKE_KEY not in investigation.model_dump_json()
    assert FAKE_KEY not in repr(investigation)


async def test_a_failed_investigation_exits_1_and_still_reports_its_cost(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = [SAMPLE_SCRIPT[0], InvestigationStoppedError("couldn't reach the model API")]
    use_script(monkeypatch, ScriptedModel(script))
    assert await oncall("--desk", desk_url) == 1
    out = capsys.readouterr().out
    assert "No Finding: couldn't reach the model API" in out
    assert "Cost:          $0.0134" in out


def interrupt_in(seconds: float) -> None:
    threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGINT)).start()


@contextmanager
def desk_in_a_thread() -> Generator[str]:
    """A Desk outside the test's thread. Ctrl-C needs the command in the main one."""
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    with (
        start_blocking_portal() as portal,
        portal.wrap_async_context_manager(running_desk(lab)) as url,
    ):
        yield url


def test_ctrl_c_during_a_model_call_prints_the_record(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class SlowSecondTurn(ScriptedModel):
        async def send(
            self,
            *,
            tool_replies: Sequence[ToolReply] = (),
            text: str | None = None,
            may_call_tools: bool = True,
        ) -> ModelTurn:
            if tool_replies:
                interrupt_in(0.1)
                await anyio.sleep(30)
            return await super().send(text=text)

    use_script(monkeypatch, SlowSecondTurn(SAMPLE_SCRIPT))
    with desk_in_a_thread() as url, pytest.raises(SystemExit) as raised:
        cli.main(["--desk", url])
    assert raised.value.code == 1
    captured = capsys.readouterr()
    assert "No Finding: interrupted before it finished" in captured.out
    assert "Tool calls:    4" in captured.out
    assert "Cost:          $0.0134" in captured.out
    assert "Traceback" not in captured.err


def test_ctrl_c_before_the_incident_is_read_is_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def never_connects(url: str, login: object) -> AsyncGenerator[None]:
        interrupt_in(0.1)
        await anyio.sleep(30)
        yield

    monkeypatch.setattr(cli, "connect_to_desk", never_connects)
    with pytest.raises(SystemExit) as raised:
        cli.main([])
    assert raised.value.code == 130
    assert capsys.readouterr().err == "oncall: interrupted\n"


class InterruptedOutput(io.StringIO):
    """Output that Ctrl-C cuts off part way, a given number of times."""

    def __init__(self, interrupts: int) -> None:
        super().__init__()
        self._interrupts = interrupts

    def write(self, text: str) -> int:
        if self._interrupts:
            self._interrupts -= 1
            super().write(text[:20])
            raise KeyboardInterrupt
        return super().write(text)


@pytest.mark.parametrize(("interrupts", "exit_code"), [(1, 0), (2, 130)])
async def test_ctrl_c_while_printing_still_prints_the_whole_record_once(
    desk_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interrupts: int,
    exit_code: int,
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    output = InterruptedOutput(interrupts)
    monkeypatch.setattr("sys.stdout", output)
    assert await oncall("--desk", desk_url) == exit_code
    printed_in_full = output.getvalue().count("# Time to diagnose")
    # A second Ctrl-C means it: stop, but still without a traceback.
    assert printed_in_full == (1 if interrupts == 1 else 0)
    assert capsys.readouterr().err == ("" if interrupts == 1 else "oncall: interrupted\n")


@pytest.mark.parametrize("interrupts", [1, 2])
def test_ctrl_c_while_connections_close_still_prints_the_finding(
    interrupts: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def slow_to_close(name: str, api_key: str) -> AsyncGenerator[ScriptedModel]:
        yield ScriptedModel(SAMPLE_SCRIPT)
        interrupt_in(0.1)
        try:
            await anyio.sleep(30)
        except asyncio.CancelledError:
            if interrupts == 1:
                raise
            interrupt_in(0.1)
            await anyio.sleep(30)

    monkeypatch.setattr(cli, "ClaudeModel", slow_to_close)
    with desk_in_a_thread() as url:
        cli.main(["--desk", url])
    captured = capsys.readouterr()
    assert "The disk sda in pve-3 is failing." in captured.out
    assert captured.out.count("# Time to diagnose") == 1
    assert captured.err == ""


async def test_an_error_while_connections_close_still_prints_the_finding(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @asynccontextmanager
    async def fails_to_close(name: str, api_key: str) -> AsyncGenerator[ScriptedModel]:
        yield ScriptedModel(SAMPLE_SCRIPT)
        raise OSError("connection reset")

    monkeypatch.setattr(cli, "ClaudeModel", fails_to_close)
    assert await oncall("--desk", desk_url) == 0
    assert "The disk sda in pve-3 is failing." in capsys.readouterr().out


async def test_a_reader_that_stops_early_is_not_an_error(desk_url: str) -> None:
    # A real process and pipe: Python also writes to stdout as it exits.
    script = (
        "import sys; from contextlib import asynccontextmanager;"
        "from ops_desk.oncall import cli; from tests.scripted_model import *\n"
        "@asynccontextmanager\n"
        "async def build(name, api_key): yield ScriptedModel(SAMPLE_SCRIPT)\n"
        "cli.ClaudeModel = build\n"
        "sys.stdin.read()\n"
        "cli.main(sys.argv[1:])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, "--desk", desk_url],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=Path(__file__).parents[1],
    )
    assert process.stdout is not None
    # Closed before the agent gets to print, which makes the first write fail.
    process.stdout.close()
    process.stdout = None
    _, error = await anyio.to_thread.run_sync(functools.partial(process.communicate, b"", 60))
    assert error == b""
    assert process.returncode == 0


# --- Not starting at all: exit 2, one line on stderr, no model call -----------


async def test_a_missing_key_stops_before_anything_else(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert await oncall() == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/mcp", "not-a-url"])
async def test_an_unreachable_desk_is_a_clear_error(
    url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await oncall("--desk", url) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith(f"oncall: can't reach a Desk at {url}: ")
    assert "Traceback" not in captured.err
    assert "TaskGroup" not in captured.err


async def test_a_wrong_path_on_a_real_server_is_a_clear_error(
    desk_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await oncall("--desk", desk_url.replace("/mcp", "/nope")) == 2
    assert "can't reach a Desk at" in capsys.readouterr().err


async def test_an_unknown_incident_is_a_clear_error(
    desk_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await oncall("--desk", desk_url, "--incident", "INC-9") == 2
    assert "no Incident has the id 'INC-9'; Incident ids: INC-1" in capsys.readouterr().err


async def test_a_desk_without_an_incident_is_a_clear_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with running_desk(SimulatedLab(load_scenario(BASE_SCENARIO))) as url:
        assert await oncall("--desk", url) == 2
    assert "has no Incident" in capsys.readouterr().err


async def test_with_more_than_one_incident_the_caller_chooses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "two.yaml"
    path.write_text(TWO_INCIDENTS)
    use_script(monkeypatch, ScriptedModel([SAMPLE_SCRIPT[-1]]))
    async with running_desk(SimulatedLab(load_scenario(path))) as url:
        assert await oncall("--desk", url) == 2
        assert "ask for one by id: INC-1, INC-2" in capsys.readouterr().err
        assert await oncall("--desk", url, "--incident", "INC-2") == 0
    assert capsys.readouterr().out.startswith("Incident INC-2: nas-1 is slow")


# --- The connection --------------------------------------------------------------


async def test_a_desk_that_stops_answering_stops_the_investigation() -> None:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    stop = anyio.Event()
    stopped = anyio.Event()
    urls: list[str] = []

    async def serve(*, task_status: TaskStatus[None]) -> None:
        async with running_desk(lab) as url:
            urls.append(url)
            task_status.started()
            await stop.wait()
        stopped.set()

    async with anyio.create_task_group() as tasks:
        await tasks.start(serve)
        async with connect_to_desk(urls[0]) as desk:
            stop.set()
            await stopped.wait()
            with pytest.raises(InvestigationStoppedError, match="stopped answering during"):
                await desk.call("list_hosts", {})


def test_only_tools_marked_read_only_are_offered() -> None:
    # ADR-0002, from the agent's side: it can't act, whatever server it is given.
    def tool(name: str, annotations: ToolAnnotations | None) -> Tool:
        return Tool(name=name, input_schema={"type": "object"}, annotations=annotations)

    tools = [
        tool("look", ToolAnnotations(read_only_hint=True)),
        tool("restart", ToolAnnotations(read_only_hint=False)),
        tool("unmarked", None),
    ]
    assert [spec.name for spec in read_only_tools(tools)] == ["look"]
