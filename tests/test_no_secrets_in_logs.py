"""No token or API key ever reaches a log line or a trace, whole or in part.

Both commands run as real processes, at debug level, through what works and what
fails, and every line they write is searched. The safety net (`logs._mask`) is
off, because it would hide a leak in what is meant to be the guarantee. Both also
send their spans to a collector here, and everything it receives is searched: names,
attributes, events, status and resource.

`test_this_check_finds_a_leak` runs the same thing with ordinary logging and
ordinary tracing instead, and must find the secrets.
"""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx2
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth

from ops_desk.tracing import ATTRIBUTES
from tests.fake_collector import FakeCollector, running_collector, values
from tests.fake_issuer import FakeIssuer, running_issuer
from tests.helpers import leaked_parts, log_lines
from tests.serving import free_port

pytestmark = pytest.mark.anyio

ROOT = Path(__file__).parents[1]
SCENARIO = "failing-disk"

# What each process does before it starts. `ordinary` is the logging that both
# commands had before: the libraries' own text, with tracebacks. It also hands our
# tracer provider to everyone, which is how the MCP SDK's own spans get out.
SAFE = "logs._mask = lambda line: line"
ORDINARY = (
    "import logging\n"
    "logs.configure = lambda *_, **__: logging.basicConfig(level=logging.DEBUG, force=True)\n"
    "from opentelemetry import trace\n"
    "from ops_desk import tracing\n"
    "start = tracing.start\n"
    "def share(*args, **options):\n"
    "    start(*args, **options)\n"
    "    trace.set_tracer_provider(tracing._tracing.provider)\n"
    "tracing.start = share"
)

# A Desk with two faults of its own: a tool that crashes, and a crash while a
# token is being checked. Both exceptions quote a token.
DESK = """
import os, sys
from ops_desk import logs
{logging}
from ops_desk.desk.__main__ import main
from ops_desk.desk.access_tokens import AuthKitTokenVerifier
from ops_desk.lab.simulated import SimulatedLab

def crash(self, host):
    raise RuntimeError(f"Authorization: Bearer {{os.environ['TEST_TOKEN']}}")

async def verify(self, token):
    if token == os.environ["TEST_CRASH_TOKEN"]:
        raise RuntimeError(f"can't check {{token}}")
    return await verify_token(self, token)

verify_token = AuthKitTokenVerifier.verify_token
AuthKitTokenVerifier.verify_token = verify
SimulatedLab.get_gpu_status = crash
main(sys.argv[1:])
"""

# The real agent with the real Anthropic adapter. Only the API's side is scripted.
AGENT = """
import functools, os, sys
from ops_desk import logs
{logging}
import httpx2
from ops_desk.oncall import cli
from ops_desk.oncall.claude import ClaudeModel
from tests.scripted_model import NOTHING_WRONG
from tests.test_oncall_claude import client_answering, message, text

how = os.environ["TEST_HOW"]
turns = [
    message(
        *(
            {{"type": "tool_use", "id": f"toolu_{{name}}", "name": name, "input": given}}
            for name, given in [
                ("get_host", {{"name": "pve-3"}}),
                ("get_host", {{"name": "pve-9"}}),
                ("get_gpu_status", {{"host": "gpu-1"}}),
            ]
        ),
        stop_reason="tool_use",
    ),
    message(text(NOTHING_WRONG.model_dump_json())),
]

def answer(request):
    assert request.headers["authorization"] == f"Bearer {{os.environ['ANTHROPIC_API_KEY']}}"
    if how == "refused":
        error = {{"type": "authentication_error", "message": str(request.headers.raw)}}
        return httpx2.Response(401, json={{"type": "error", "error": error}})
    if how == "unreachable":
        raise httpx2.ConnectError(f"can't send {{request.headers.raw}}", request=request)
    return httpx2.Response(200, json=turns.pop(0))

def crash(investigation):
    raise RuntimeError(f"{{os.environ['ANTHROPIC_API_KEY']}} {{os.environ['ONCALL_DESK_TOKEN']}}")

if how == "crash":
    cli._print = crash
cli.ClaudeModel = functools.partial(ClaudeModel, http_client=client_answering(answer))
cli.main(sys.argv[1:])
"""


@pytest.fixture
async def issuer() -> AsyncIterator[FakeIssuer]:
    async with running_issuer(f"http://127.0.0.1:{free_port()}/mcp") as issuer:
        yield issuer


def environment(**extra: str) -> dict[str, str]:
    kept = {name: value for name, value in os.environ.items() if not name.startswith("DESK_")}
    return kept | {"ANTHROPIC_LOG": "debug", "PYTHONPATH": str(ROOT)} | extra


def tracing_to(collector: FakeCollector, headers: str) -> dict[str, str]:
    return {
        "OTEL_EXPORTER_OTLP_ENDPOINT": collector.url,
        "OTEL_EXPORTER_OTLP_HEADERS": headers,
    }


@contextmanager
def running_desk_process(
    issuer: FakeIssuer, logging: str, token: str, crash_token: str, tracing: dict[str, str]
) -> Generator[list[str]]:
    """A Desk in a process of its own. All its output is in the list afterwards."""
    base_url = issuer.resource.removesuffix("/mcp")
    port = base_url.rpartition(":")[2]
    process = subprocess.Popen(
        [sys.executable, "-c", DESK.format(logging=logging)]
        + ["--port", port, "--scenario", SCENARIO, "--log-level", "debug"]
        + ["--auth-issuer", issuer.url, "--public-url", base_url]
        + ["--allowed-users", "user_allowed"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=environment(TEST_TOKEN=token, TEST_CRASH_TOKEN=crash_token, **tracing),
        cwd=ROOT,
    )
    output: list[str] = []
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", int(port)), timeout=1).close()
                break
            except OSError:
                assert process.poll() is None, process.communicate()[0]
                assert time.monotonic() < deadline
                time.sleep(0.05)
        yield output
    finally:
        process.terminate()
        output.append(process.communicate(timeout=20)[0])


async def run_agent(
    issuer: FakeIssuer, logging: str, how: str, key: str, token: str, tracing: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", AGENT.format(logging=logging)]
            + ["--desk", issuer.resource, "--log-level", "debug"],
            capture_output=True,
            text=True,
            env=environment(
                TEST_HOW=how, ANTHROPIC_API_KEY=key, ONCALL_DESK_TOKEN=token, **tracing
            ),
            cwd=ROOT,
            check=False,
            timeout=60,
        )

    return await anyio.to_thread.run_sync(run)


async def misuse(issuer: FakeIssuer, crash_token: str) -> None:
    """Every way to be refused, and tokens put where they don't belong."""
    url = issuer.resource
    good = issuer.token()
    headers: list[dict[str, str]] = [
        {},
        {"Authorization": good},
        {"Authorization": f"Bearer {good[:-6]}AAAAAA"},
        {"Authorization": f"Bearer {issuer.token(exp=int(time.time()) - 3600)}"},
        {"Authorization": f"Bearer {issuer.token(scope='openid')}"},
        {"Authorization": f"Bearer {issuer.token(sub='user_stranger')}"},
        {"Authorization": f"Bearer {crash_token}"},
        {"Authorization": f"Bearer {good}", "Host": good},
        {"Authorization": f"Bearer {good}", "Origin": f"http://{good}"},
        {"Authorization": f"Bearer {good}", "Mcp-Session-Id": good},
    ]
    # A connection for each request, because the Desk hangs up after some of these.
    limits = httpx2.Limits(max_keepalive_connections=0)
    async with httpx2.AsyncClient(timeout=20, limits=limits) as client:
        for sent in headers:
            await client.post(url, headers=sent, json={}, params={"access_token": good})
        await client.get(url.replace("/mcp", f"/{good}"), params={"code": good})
        body = f'{{"jsonrpc": "2.0", "id": "{good}", "method": "{good}"'
        for content in (body, f"{body}}}"):
            await client.post(
                url,
                headers={"Authorization": f"Bearer {good}", "Content-Type": "application/json"},
                content=content,
            )
    async with Client(url, auth=BearerAuth(good)) as client:
        await client.call_tool("list_hosts", {})
        await client.call_tool("get_host", {"name": good})
        await client.call_tool("get_host", {good: good})
        await client.call_tool(good, {})


def leaks(output: str, wanted: list[str]) -> set[str]:
    return {secret for secret in wanted if leaked_parts(output, secret)}


async def run_everything(
    issuer: FakeIssuer, logging: str, collector: FakeCollector
) -> tuple[str, dict[str, subprocess.CompletedProcess[str]], list[str]]:
    """What the Desk wrote, how each run of the agent went, and every secret there was."""
    # Random, so that no pattern could know it.
    key, tracing_key = secrets.token_hex(24), secrets.token_hex(24)
    tracing = tracing_to(collector, f"x-honeycomb-team={tracing_key}")
    token, crash_token = issuer.token(), issuer.token()
    agents: dict[str, subprocess.CompletedProcess[str]] = {}
    with running_desk_process(issuer, logging, token, crash_token, tracing) as output:
        await misuse(issuer, crash_token)
        for how in ("works", "refused", "unreachable", "crash"):
            # A header without its name. The exporter complains and quotes it.
            malformed = tracing_to(collector, tracing_key)
            settings = malformed if how == "unreachable" else tracing
            agents[how] = await run_agent(issuer, logging, how, key, token, settings)
        # Last: from here on the Desk can't check a token it hasn't seen the key of.
        issuer.jwks_status = 500
        issuer.rotate_key()
        with pytest.raises(BaseException):  # noqa: B017 - whatever the client makes of it
            async with Client(issuer.resource, auth=BearerAuth(issuer.token())) as client:
                await client.list_tools()
    return output[0], agents, [key, tracing_key, *issuer.secrets]


async def test_no_secret_reaches_a_log_line_or_a_trace(issuer: FakeIssuer) -> None:
    with running_collector() as collector:
        desk, agents, wanted = await run_everything(issuer, SAFE, collector)

    # First, that all of it did happen and was logged.
    desk_lines = log_lines(desk)
    assert {line["process"] for line in desk_lines} == {"desk"}
    calls = {line["outcome"] for line in desk_lines if line["event"] == "tool call"}
    assert calls == {"ok", "caller_error", "crash"}
    statuses = {line["status"] for line in desk_lines if line["event"] == "request"}
    assert {200, 401, 403, 404, 421, 500, 503} <= statuses
    crashed = [line for line in desk_lines if "exception" in line]
    assert len(crashed) >= 2

    assert {how: run.returncode for how, run in agents.items()} == {
        "works": 0,
        "refused": 1,
        "unreachable": 1,
        "crash": 1,
    }
    agent_lines: dict[str, list[dict[str, Any]]] = {
        how: log_lines(run.stderr) for how, run in agents.items()
    }
    outcomes = [line["outcome"] for line in agent_lines["works"] if line["event"] == "tool call"]
    assert outcomes == ["ok", "ok", "tool_error", "tool_error"]
    assert agent_lines["crash"][-1]["event"] == "uncaught exception"
    assert agents["works"].stdout.startswith("Incident INC-1")
    assert '"event"' not in agents["works"].stdout

    # Then, that no line has any part of a secret.
    everything = desk + "".join(run.stderr for run in agents.values())
    assert len(wanted) >= 6
    assert leaks(everything, wanted) == set()
    # Nor does the agent's log ever name the Scenario.
    assert all(SCENARIO not in run.stderr for run in agents.values())

    # The same goes for the spans: that they are all there, and what isn't in them.
    in_desk = {str(values(span.attributes)["ops_desk.outcome"]) for span in collector.spans("desk")}
    assert in_desk == {"ok", "caller_error", "crash"}
    in_agent = [span for span in collector.spans("oncall") if span.name == "invoke_agent oncall"]
    endings = sorted(str(values(span.attributes)["ops_desk.outcome"]) for span in in_agent)
    assert endings == ["finding", "finding", "no_finding", "no_finding"]
    assert "opentelemetry.util.re" in {line["logger"] for line in agent_lines["unreachable"]}
    assert leaks(collector.text(), wanted) == set()
    for span in [*collector.spans("desk"), *collector.spans("oncall")]:
        assert set(values(span.attributes)) <= ATTRIBUTES
        assert (list(span.events), span.status.message, span.trace_state) == ([], "", "")
    assert SCENARIO in collector.text("desk")
    assert SCENARIO not in collector.text("oncall")


async def test_this_check_finds_a_leak(issuer: FakeIssuer) -> None:
    with running_collector() as collector:
        desk, agents, wanted = await run_everything(issuer, ORDINARY, collector)
    key, tracing_key, token, crash_token, *_ = wanted
    assert {token, crash_token} <= leaks(desk, wanted)
    for how in ("unreachable", "crash"):
        assert key in leaks(agents[how].stderr, wanted), how
    assert tracing_key in leaks(agents["unreachable"].stderr, wanted)
    assert leaks(collector.text("desk"), wanted)
