"""`uv run oncall`: the whole command, against a real local Desk."""

from __future__ import annotations

import functools
from collections.abc import AsyncIterator
from importlib.metadata import entry_points
from pathlib import Path

import anyio
import pytest
from anyio.abc import TaskStatus
from mcp.types import Tool, ToolAnnotations

from ops_desk.lab.scenario import BASE_SCENARIO, SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli
from ops_desk.oncall.claude import ClaudeModel
from ops_desk.oncall.config import AgentConfig
from ops_desk.oncall.desk_client import connect_to_desk, read_only_tools
from ops_desk.oncall.errors import InvestigationStoppedError
from tests.scripted_model import NOTHING_WRONG, SAMPLE_SCRIPT, ScriptedModel
from tests.test_desk_mcp import running_desk
from tests.test_oncall_claude import TOOL_USE, Api, client_answering, message, text

pytestmark = pytest.mark.anyio

# Shaped like nothing real, so the secret scanner stays quiet.
FAKE_KEY = "not-a-real-key"

TWO_INCIDENTS = """\
name: two-incidents
seed: 1
lab_clock: 2026-12-01T03:00:00Z
incidents:
  - {id: INC-1, summary: pve-1 is slow, fired_at: 2026-12-01T02:00:00Z, subject: pve-1}
  - {id: INC-2, summary: nas-1 is slow, fired_at: 2026-12-01T02:30:00Z, subject: nas-1}
"""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk(lab) as url:
        yield url


def use_script(monkeypatch: pytest.MonkeyPatch, model: ScriptedModel) -> None:
    def build(name: str, api_key: str) -> ScriptedModel:
        model.name = name
        return model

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


@pytest.mark.parametrize("limit", ["0", "-1", "many"])
def test_a_useless_tool_call_limit_is_refused(limit: str) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.parse_args(["--max-tool-calls", limit])
    assert raised.value.code == 2


async def test_one_command_prints_a_finding_and_time_to_diagnose(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", desk_url, "--incident", "INC-1") == 0
    out = capsys.readouterr().out
    assert "The disk sda in pve-3 is failing." in out
    assert "## Recommended actions\n\n1. Check" in out
    time_to_diagnose = out.split("# Time to diagnose")[1]
    assert "Tool calls:    5" in time_to_diagnose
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
    monkeypatch.setattr(
        cli,
        "ClaudeModel",
        functools.partial(ClaudeModel, http_client=client_answering(api.handle)),
    )
    assert await oncall("--desk", desk_url) == 0
    captured = capsys.readouterr()
    assert "Nothing is wrong." in captured.out
    assert "198.51.100.11" in api.requests[1]["messages"][2]["content"][0]["content"]
    assert FAKE_KEY not in captured.out + captured.err


async def test_the_record_never_holds_the_key(desk_url: str) -> None:
    api = Api(message(text(NOTHING_WRONG.model_dump_json())))
    model = ClaudeModel("claude-sonnet-5-5", FAKE_KEY, client_answering(api.handle))
    investigation = await cli.run(cli.parse_args(["--desk", desk_url]), model)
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
