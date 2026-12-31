"""What the Desk logs about requests and tool calls."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.oauth import BearerAuth
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.types import ASGIApp, Receive, Scope, Send
from uvicorn.lifespan.on import LifespanOn

from ops_desk import logs
from ops_desk.desk.access_tokens import RefusedError, SigningKeys
from ops_desk.desk.app import create_app
from ops_desk.desk.tool_log import logged_tool_call
from ops_desk.lab.models import Host
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from tests.helpers import log_lines, running_desk, running_desk_with_auth
from tests.serving import free_port, serving
from tests.test_desk_auth import CALLS, post

pytestmark = pytest.mark.anyio

SCENARIO = "failing-disk"


def failing_disk() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / f"{SCENARIO}.yaml"))


@pytest.fixture(autouse=True)
def configured() -> None:
    logs.configure("desk", logging.INFO, scenario=SCENARIO)


def logged(capsys: pytest.CaptureFixture[str], event: str) -> list[dict[str, Any]]:
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = log_lines(captured.err)
    assert all(line["scenario"] == SCENARIO for line in lines)
    return [line for line in lines if line["event"] == event]


# --- Tool calls ---------------------------------------------------------------------------------


async def test_every_tool_logs_its_name_outcome_and_duration(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with running_desk(failing_disk()) as url, Client(url) as client:
        for name, arguments in CALLS.items():
            result = await client.call_tool(name, arguments)
            assert not result.is_error
            # The Scenario's name gives the Fault away, so only the log has it.
            assert SCENARIO not in result.model_dump_json()
    lines = logged(capsys, "tool call")
    assert [line["tool"] for line in lines] == list(CALLS)
    for line in lines:
        assert (line["level"], line["outcome"]) == ("info", "ok")
        assert 0 <= line["seconds"] < 10
        assert "error_type" not in line


@pytest.mark.parametrize(
    ("tool", "arguments", "error_type"),
    [
        ("get_host", {"name": "my-secret"}, "NotModeledError"),
        ("get_host", {}, "ValidationError"),
        ("get_host", {"name": "pve-1", "my-secret": "x"}, "ToolError"),
        ("my-secret", {}, "ToolError"),
    ],
)
async def test_a_callers_mistake_is_not_a_crash_and_is_not_repeated(
    tool: str, arguments: dict[str, str], error_type: str, capsys: pytest.CaptureFixture[str]
) -> None:
    async with running_desk(failing_disk()) as url, Client(url) as client:
        assert (await client.call_tool(tool, arguments)).is_error
    captured = capsys.readouterr().err
    assert "my-secret" not in captured
    (line,) = [line for line in log_lines(captured) if line["event"] == "tool call"]
    assert line["tool"] == ("get_host" if tool == "get_host" else "(unknown)")
    assert (line["level"], line["outcome"]) == ("info", "caller_error")
    assert line["error_type"] == error_type


async def test_a_crash_is_an_error_with_its_place_but_not_its_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class CrashingLab(SimulatedLab):
        def get_host(self, name: str) -> Host:
            raise RuntimeError("postgresql://desk:hunter2@db.example")

    lab = CrashingLab(load_scenario(SCENARIOS / f"{SCENARIO}.yaml"))
    async with running_desk(lab) as url, Client(url) as client:
        assert (await client.call_tool("get_host", {"name": "pve-1"})).is_error
    captured = capsys.readouterr().err
    assert "hunter2" not in captured
    lines = log_lines(captured)
    (line,) = [line for line in lines if line["event"] == "tool call"]
    assert (line["level"], line["outcome"]) == ("error", "crash")
    assert line["error_type"] == "RuntimeError"
    # The SDK's own line says where.
    assert any("in get_host" in str(line.get("exception")) for line in lines)


def test_a_call_that_is_cut_off_is_neither(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(asyncio.CancelledError), logged_tool_call("get_host"):
        raise asyncio.CancelledError
    (line,) = logged(capsys, "tool call")
    assert (line["level"], line["outcome"]) == ("info", "cancelled")


async def test_a_trace_id_set_around_the_request_reaches_the_tool_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The MCP SDK runs tools in other tasks. #13 sets the ID in middleware too.
    def traced(app: ASGIApp) -> ASGIApp:
        async def call(scope: Scope, receive: Receive, send: Send) -> None:
            with logs.use_trace_id("trace-1"):
                await app(scope, receive, send)

        return call

    port = free_port()
    async with (
        serving(traced(create_app(failing_disk())), port),
        Client(f"http://127.0.0.1:{port}/mcp") as client,
    ):
        await client.call_tool("list_hosts", {})
    lines = log_lines(capsys.readouterr().err)
    assert {"request", "tool call"} <= {line["event"] for line in lines}
    assert {line.get("trace_id") for line in lines} == {"trace-1"}


# --- Starting and fetching keys ----------------------------------------------------------------------


async def test_a_desk_that_fails_to_start_says_with_what(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_: object) -> None:
        raise RuntimeError("postgresql://desk:hunter2@db.example")

    monkeypatch.setattr(StreamableHTTPSessionManager, "run", fail)
    # The part of uvicorn that starts an app. The whole server would exit.
    lifespan = LifespanOn(uvicorn.Config(create_app(failing_disk()), log_config=None))
    await lifespan.startup()
    assert lifespan.should_exit
    captured = capsys.readouterr().err
    assert "hunter2" not in captured
    (line,) = [line for line in log_lines(captured) if "exception" in line]
    assert line["level"] == "error"
    assert line["exception"][0]["type"] == "builtins.RuntimeError"


async def test_a_failed_key_fetch_says_what_kind_of_failure_it_was(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The HTTP library reports all of them as a ConnectError.
    with pytest.raises(RefusedError):
        await SigningKeys(f"http://127.0.0.1:{free_port()}/oauth2/jwks").get("any")
    (line,) = logged(capsys, "signing keys not fetched")
    assert line["error_type"] == "ConnectError"
    assert "ECONNREFUSED" in [error.get("errno") for error in line["exception"]]


# --- Requests -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "status", "reason", "error_type"),
    [
        ("none", 401, "no token", None),
        ("basic", 401, "not a bearer token", None),
        ("junk", 401, "invalid token", "DecodeError"),
        ("expired", 401, "invalid token", "ExpiredSignatureError"),
        ("another desk", 401, "invalid token", "InvalidAudienceError"),
        ("no scope", 403, "insufficient scope", None),
        ("not allowed", 403, "user not allowed", None),
        ("keys", 503, "signing keys not available", None),
    ],
)
async def test_a_refusal_says_why_but_not_with_what(
    kind: str,
    status: int,
    reason: str,
    error_type: str | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with running_desk_with_auth(failing_disk()) as (url, issuer):
        if kind == "keys":
            issuer.jwks_status = 500
        header = {
            "none": None,
            "basic": "Basic dXNlcjpwYXNz",
            "junk": "Bearer junk-junk-junk",
            "expired": f"Bearer {issuer.token(exp=int(time.time()) - 3600)}",
            "another desk": f"Bearer {issuer.token(aud='https://other.example/mcp')}",
            "no scope": f"Bearer {issuer.token(scope='openid')}",
            "not allowed": f"Bearer {issuer.token(sub='user_stranger')}",
            "keys": f"Bearer {issuer.token()}",
        }[kind]
        async with httpx2.AsyncClient() as client:
            headers = {"Authorization": header} if header else {}
            response = await client.post(url, headers=headers, json={})
        assert response.status_code == status
        captured = capsys.readouterr().err
    if header:
        assert header.partition(" ")[2] not in captured
    # An id isn't a secret, but it is about a person.
    assert "user_stranger" not in captured
    (line,) = [line for line in log_lines(captured) if line["event"] == "request"]
    assert (line["level"], line["status"], line["reason"]) == ("warning", status, reason)
    assert line.get("error_type") == error_type


@pytest.mark.parametrize(
    ("header", "status", "reason"),
    [("Host", 421, "host not allowed"), ("Origin", 403, "origin not allowed")],
)
async def test_a_refused_hostname_or_origin_is_logged(
    header: str, status: int, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    async with running_desk(failing_disk()) as url, httpx2.AsyncClient() as client:
        response = await client.post(url, headers={header: "http://evil.example"}, json={})
    assert response.status_code == status
    (line,) = logged(capsys, "request")
    assert (line["status"], line["reason"]) == (status, reason)


async def test_an_allowed_request_has_no_reason(capsys: pytest.CaptureFixture[str]) -> None:
    async with running_desk_with_auth(failing_disk()) as (url, issuer):
        assert (await post(url, issuer.token())).status_code == 200
        async with Client(url, auth=BearerAuth(issuer.token())) as client:
            await client.call_tool("list_hosts", {})
    lines = logged(capsys, "request")
    assert lines
    for line in lines:
        assert (line["method"], line["path"], line["status"]) == ("POST", "/mcp", 200)
        assert "reason" not in line


async def test_health_checks_are_not_logged(capsys: pytest.CaptureFixture[str]) -> None:
    async with running_desk(failing_disk()) as url, httpx2.AsyncClient() as client:
        assert (await client.get(url.replace("/mcp", "/health"))).status_code == 200
        assert logged(capsys, "request") == []
        # One that fails is worth a line.
        assert (await client.post(url.replace("/mcp", "/health"))).status_code == 404
    (line,) = logged(capsys, "request")
    assert (line["path"], line["status"]) == ("/health", 404)


async def test_what_a_caller_puts_in_the_request_line_is_not_repeated(
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with running_desk(failing_disk()) as url, httpx2.AsyncClient() as client:
        await client.get(url.replace("/mcp", "/my-secret%0A%7B%7D"))
        await client.request("MY-SECRET", url, params={"code": "my-secret"})
    captured = capsys.readouterr().err
    assert "secret" not in captured.lower()
    first, second = [line for line in log_lines(captured) if line["event"] == "request"]
    assert (first["method"], first["path"], first["status"]) == ("GET", "(other)", 404)
    assert (second["method"], second["path"]) == ("(other)", "/mcp")
