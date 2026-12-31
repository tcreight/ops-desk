"""What the On-call agent logs, and that its output stays the Finding alone."""

from __future__ import annotations

import functools
from collections.abc import AsyncIterator

import httpx2
import pytest

from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli
from ops_desk.oncall.claude import ClaudeModel
from ops_desk.oncall.desk_client import DeskConnection, ToolOutcome
from ops_desk.oncall.errors import InvestigationStoppedError
from tests.helpers import log_lines, running_desk
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel, asks, concludes
from tests.serving import free_port
from tests.test_oncall_claude import FAKE_KEY, client_answering
from tests.test_oncall_cli import oncall, use_script

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)


@pytest.fixture
async def desk_url() -> AsyncIterator[str]:
    lab = SimulatedLab(load_scenario(SCENARIOS / "failing-disk.yaml"))
    async with running_desk(lab) as url:
        yield url


async def test_by_default_there_is_only_the_finding(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    assert await oncall("--desk", desk_url) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Incident INC-1")
    assert captured.err == ""


@pytest.mark.parametrize("how", ["flag", "variable"])
async def test_the_logs_go_to_stderr_and_never_into_the_finding(
    how: str, desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_script(monkeypatch, ScriptedModel(SAMPLE_SCRIPT))
    if how == "variable":
        monkeypatch.setenv("ONCALL_LOG_LEVEL", "info")
    assert await oncall("--desk", desk_url, *(["--log-level", "info"] * (how == "flag"))) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Incident INC-1")
    assert '"event"' not in captured.out
    # The Desk runs in this process too. Its lines are its own business.
    lines = [
        line for line in log_lines(captured.err) if line["logger"].startswith("ops_desk.oncall")
    ]
    *calls, finished, reported = lines
    assert [line["tool"] for line in calls] == [
        "get_incident",
        "get_metric_series",
        "search_logs",
        "list_containers",
        "get_metric_series",
        "get_metric_series",
    ]
    assert all(line["outcome"] == "ok" and line["seconds"] >= 0 for line in calls)
    assert finished["event"] == "investigation finished"
    assert finished["outcome"] == "finding"
    assert (reported["event"], reported["outcome"]) == ("investigation reported", "no_storage")
    assert (finished["tool_calls"], round(finished["cost_usd"], 4)) == (6, 0.0428)
    # The agent doesn't know the Scenario, whose name gives the Fault away.
    assert "failing-disk" not in captured.err


async def test_a_failed_call_says_how_it_failed(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def goes_away(self: DeskConnection, name: str, arguments: object) -> ToolOutcome:
        if name == "list_hosts":
            raise InvestigationStoppedError("the Desk stopped answering")
        return await call(self, name, {"name": "pve-9"} if name == "get_host" else {})

    call = DeskConnection.call
    monkeypatch.setattr(DeskConnection, "call", goes_away)
    script = [asks(("get_host", {}), ("made-up", {}), ("list_hosts", {})), concludes()]
    use_script(monkeypatch, ScriptedModel(script))
    assert await oncall("--desk", desk_url, "--log-level", "info") == 1
    error = capsys.readouterr().err
    # The model could call a tool anything.
    assert "made-up" not in error
    lines = [line for line in log_lines(error) if line["logger"].startswith("ops_desk.oncall")]
    assert [(line.get("tool"), line.get("outcome"), line["level"]) for line in lines] == [
        ("get_incident", "ok", "info"),
        ("get_host", "tool_error", "info"),
        ("(unknown)", "tool_error", "info"),
        ("list_hosts", "stopped", "warning"),
        (None, None, "warning"),
        (None, "no_finding", "info"),
        (None, "no_storage", "info"),
    ]


@pytest.mark.parametrize(("status", "cause"), [(400, "BadRequestError"), (529, "OverloadedError")])
async def test_why_an_investigation_stopped_shows_by_default(
    status: int,
    cause: str,
    desk_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Skip the SDK's own waits between retries.
    monkeypatch.setattr("anthropic._base_client.INITIAL_RETRY_DELAY", 0)
    body = {"type": "error", "error": {"type": "some_error", "message": "a reason"}}
    http_client = client_answering(lambda _: httpx2.Response(status, json=body))
    monkeypatch.setattr(cli, "ClaudeModel", functools.partial(ClaudeModel, http_client=http_client))
    assert await oncall("--desk", desk_url) == 1
    error = capsys.readouterr().err
    assert "a reason" not in error
    (line,) = [line for line in log_lines(error) if line["logger"].startswith("ops_desk.oncall")]
    assert (line["level"], line["event"]) == ("warning", "investigation stopped")
    assert line["error_type"] == cause
    # What it was, and what caused it, by type and place alone.
    assert line["exception"][0]["type"].endswith(".InvestigationStoppedError")
    assert line["exception"][1]["type"].endswith(f".{cause}")


async def test_a_model_api_that_refuses_connections_says_what_the_system_said(
    desk_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("anthropic._base_client.INITIAL_RETRY_DELAY", 0)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{free_port()}")
    assert await oncall("--desk", desk_url) == 1
    lines = log_lines(capsys.readouterr().err)
    (line,) = [line for line in lines if line["event"] == "investigation stopped"]
    assert line["error_type"] == "APIConnectionError"
    kinds = [error["type"] for error in line["exception"]]
    # Not the end of it: the reason is further down.
    assert kinds.index("anthropic.APIConnectionError") < len(kinds) - 1
    assert "ECONNREFUSED" in str(line["exception"])


async def test_run_without_its_cli_the_agent_writes_nothing_to_stdout(
    desk_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    await cli.investigate_on_desk(
        cli.parse_args(["--desk", desk_url]), ScriptedModel(SAMPLE_SCRIPT)
    )
    assert capsys.readouterr().out == ""
