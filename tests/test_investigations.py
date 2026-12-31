"""`POST /investigations`: who may store an Investigation, and what is kept of it.

`test_the_agents_own_report_is_stored_in_full` is what holds the two halves of
the contract together: the agent and the Desk can't import each other's model
(ADR-0004), so the agent's real output goes to the real endpoint here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import anyio
import httpx2
import psycopg
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth
from psycopg.rows import dict_row

from ops_desk import logs
from ops_desk.desk import investigation_routes
from ops_desk.desk.auth import INVESTIGATIONS_WRITE, LAB_READ
from ops_desk.desk.database import Database
from ops_desk.desk.investigation_report import (
    MAX_REPORT_BYTES,
    InvestigationReport,
    has_too_many_values,
)
from ops_desk.desk.investigation_store import InvestigationStore, Stored
from ops_desk.lab.scenario import SCENARIOS, load_scenario
from ops_desk.lab.simulated import SimulatedLab
from ops_desk.oncall import cli
from ops_desk.oncall.desk_login import TOKEN_VARIABLE, desk_login
from ops_desk.oncall.desk_report import report_body
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import ModelTurn
from ops_desk.oncall.records import (
    Finding,
    Incident,
    Investigation,
    Remark,
    TimeToDiagnose,
    TokenUsage,
    ToolCall,
)
from tests.fake_issuer import FakeIssuer
from tests.helpers import log_lines, running_desk, running_desk_with_auth
from tests.scripted_model import SAMPLE_SCRIPT, ScriptedModel, asks, concludes
from tests.test_desk_auth import BAD_TOKENS, CALLS

pytestmark = pytest.mark.anyio

BOTH = f"{LAB_READ} {INVESTIGATIONS_WRITE}"
# It gives the Fault away, which is why the agent must never be told it.
SCENARIO = "failing-disk"


def failing_disk() -> SimulatedLab:
    return SimulatedLab(load_scenario(SCENARIOS / f"{SCENARIO}.yaml"))


@pytest.fixture
async def desk(database: Database) -> AsyncIterator[tuple[str, FakeIssuer]]:
    store = InvestigationStore(database, SCENARIO)
    async with running_desk_with_auth(failing_disk(), store=store) as running:
        yield running


async def post(url: str, body: bytes | dict[str, Any], token: str | None = None) -> httpx2.Response:
    """`url` is the MCP endpoint, as everywhere else in the tests."""
    async with httpx2.AsyncClient(timeout=20) as client:
        return await client.post(
            url.replace("/mcp", "/investigations"),
            content=body if isinstance(body, bytes) else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}"} if token else {},
        )


async def investigated(
    url: str, issuer: FakeIssuer, script: Sequence[ModelTurn | Exception], model: str
) -> Investigation:
    """What the agent really has at the end of an Investigation of this Desk."""
    login = desk_login({TOKEN_VARIABLE: issuer.token(scope=LAB_READ)}, url, may_ask=False)
    return await cli.investigate_on_desk(
        cli.parse_args(["--desk", url]), ScriptedModel(script, name=model), login
    )


def rows(database: Database, table: str) -> list[dict[str, Any]]:
    order = {
        "tool_calls": "investigation_id, position",
        "remarks": "investigation_id, turn",
        "investigations": "reported_at",
    }[table]
    with database.connect() as connection:
        cursor = connection.cursor(row_factory=dict_row)
        return cursor.execute(f"SELECT * FROM {table} ORDER BY {order}".encode()).fetchall()


def read_back(database: Database, stored_id: str) -> Investigation:
    """The agent's own record again, from nothing but the database."""
    (row,) = [row for row in rows(database, "investigations") if str(row["id"]) == stored_id]
    calls = [c for c in rows(database, "tool_calls") if str(c["investigation_id"]) == stored_id]
    assert [call["position"] for call in calls] == list(range(1, len(calls) + 1))
    remarks = [r for r in rows(database, "remarks") if str(r["investigation_id"]) == stored_id]
    finding = None
    if row["failure"] is None:
        finding = Finding(
            evidence=row["evidence"],
            diagnosis=row["diagnosis"],
            recommended_actions=row["recommended_actions"],
        )
    return Investigation(
        incident=Incident(
            id=row["incident_id"],
            summary=row["incident_summary"],
            fired_at=row["incident_fired_at"],
            subject=row["incident_subject"],
        ),
        model=row["model"],
        max_tool_calls=row["max_tool_calls"],
        tool_calls=tuple(
            ToolCall(**{name: call[name] for name in ToolCall.model_fields}) for call in calls
        ),
        remarks=tuple(Remark(turn=remark["turn"], text=remark["text"]) for remark in remarks),
        finding=finding,
        failure=row["failure"],
        time_to_diagnose=TimeToDiagnose(
            tool_calls=len(calls),
            tokens=TokenUsage(
                uncached_input=row["uncached_input_tokens"],
                cache_write=row["cache_write_tokens"],
                cache_read=row["cache_read_tokens"],
                output=row["output_tokens"],
            ),
            cost_usd=row["cost_usd"],
            wall_seconds=row["wall_seconds"],
        ),
    )


# --- The round trip ----------------------------------------------------------------

ODD_CALLS = asks(
    ("get_host", {"name": 'quote " \\ back\nslash é 磁盘 🔥 \\u0000'}),
    ("no_such_tool", {"nested": {"list": [1, 2.5, None, True], "empty": {}}}),
)
RUNS: dict[str, tuple[Sequence[ModelTurn | Exception], str]] = {
    "a Finding": (SAMPLE_SCRIPT, "claude-sonnet-5-5"),
    "a failure": (
        [SAMPLE_SCRIPT[0], InvestigationStoppedError("couldn't reach the model API")],
        "claude-sonnet-5-5",
    ),
    "tool errors and odd text": ([ODD_CALLS, concludes()], "claude-sonnet-5-5"),
    "an unknown price": (SAMPLE_SCRIPT, "claude-haiku-5-5"),
    "remarks beside tool calls": (
        [
            asks(("list_hosts", {}), ("list_containers", {}), remark="First,\nthe hosts. 磁盘"),
            asks(("get_host", {"name": "pve-3"})),
            asks(("get_host", {"name": "pve-2"}), remark="Compare."),
            dataclasses.replace(concludes(), remark="That settles it."),
        ],
        "claude-sonnet-5-5",
    ),
    "no cost at all": ([InvestigationStoppedError("no")], "claude-sonnet-5-5"),
}


@pytest.mark.parametrize("run", RUNS)
async def test_the_agents_own_report_is_stored_in_full(
    run: str, desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    script, model = RUNS[run]
    investigation = await investigated(url, issuer, script, model)
    response = await post(url, report_body(investigation, uuid4()), issuer.token(scope=BOTH))
    assert response.status_code == 201, response.text
    # Everything the agent knows: the Incident, each tool call in order with its
    # turn, arguments, result, error state and time, the model, tokens, cost, wall
    # time, and the Finding or the failure.
    assert read_back(database, response.json()["id"]) == investigation

    (row,) = rows(database, "investigations")
    assert row["scenario"] == SCENARIO
    assert row["reported_by"] == "user_allowed"


async def test_an_unknown_cost_is_not_stored_as_zero(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    for run, cost in (("an unknown price", None), ("no cost at all", Decimal(0))):
        script, model = RUNS[run]
        investigation = await investigated(url, issuer, script, model)
        assert investigation.time_to_diagnose.cost_usd == cost
        await post(url, report_body(investigation, uuid4()), issuer.token(scope=BOTH))
    assert [row["cost_usd"] for row in rows(database, "investigations")] == [None, Decimal(0)]


# --- A report to change, for everything below ------------------------------------------


def a_report(**changes: Any) -> dict[str, Any]:
    incident = failing_disk().get_incident()
    investigation = Investigation(
        incident=Incident.model_validate_json(incident.model_dump_json()),
        model="claude-sonnet-5-5",
        max_tool_calls=30,
        tool_calls=(
            ToolCall(
                turn=0, name="get_incident", arguments={}, result="{}", is_error=False, seconds=0.1
            ),
        ),
        finding=Finding(evidence=["one"], diagnosis="two", recommended_actions=[]),
        time_to_diagnose=TimeToDiagnose(
            tool_calls=1, tokens=TokenUsage(), cost_usd=None, wall_seconds=1.5
        ),
    )
    return {**json.loads(report_body(investigation, uuid4())), **changes}


# --- Who may write ----------------------------------------------------------------------


async def test_without_a_token_nothing_is_stored(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, _ = desk
    response = await post(url, a_report())
    assert response.status_code == 401
    metadata = url.replace("/mcp", "/.well-known/oauth-protected-resource/mcp")
    assert f'resource_metadata="{metadata}"' in response.headers["WWW-Authenticate"]
    assert rows(database, "investigations") == []


@pytest.mark.parametrize("scope", [LAB_READ, None, "investigations:writer", "investigations"])
async def test_a_token_without_the_scope_gets_403(
    scope: str | None, desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    response = await post(url, a_report(), issuer.token(scope=scope))
    assert response.status_code == 403
    challenge = response.headers["WWW-Authenticate"]
    assert 'error="insufficient_scope"' in challenge
    assert f'scope="{INVESTIGATIONS_WRITE}"' in challenge
    assert rows(database, "investigations") == []


@pytest.mark.parametrize("kind", BAD_TOKENS)
async def test_a_token_the_mcp_endpoint_refuses_is_refused_here_too(
    kind: str, desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    # As good as each one gets otherwise: the scope isn't what is wrong with it.
    grant = issuer.claims
    issuer.claims = lambda **changes: grant(**{"scope": BOTH, **changes})  # type: ignore[method-assign]
    response = await post(url, a_report(), BAD_TOKENS[kind](issuer))
    assert response.status_code == 401
    assert rows(database, "investigations") == []


async def test_a_person_who_is_not_on_the_allowlist_gets_403(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    response = await post(url, a_report(), issuer.token(sub="user_stranger", scope=BOTH))
    assert response.status_code == 403
    assert "user_stranger is not on this Desk's allowlist" in response.text
    assert rows(database, "investigations") == []


async def test_both_endpoints_share_the_signing_keys(desk: tuple[str, FakeIssuer]) -> None:
    # Otherwise each would have its own limit on how often AuthKit is asked.
    url, issuer = desk
    await post(url, a_report(), issuer.token(scope=BOTH))
    async with Client(url, auth=BearerAuth(issuer.token())) as client:
        await client.list_tools()
    assert issuer.jwks_fetches == 1


async def test_the_reporter_comes_from_the_token_and_never_the_body(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    for field in ("reported_by", "scenario", "id"):
        response = await post(
            url, a_report(**{field: "user_somebody_else"}), issuer.token(scope=BOTH)
        )
        assert response.status_code == 422
        assert "user_somebody_else" not in response.text
    assert rows(database, "investigations") == []


# --- A Desk that stores nothing ----------------------------------------------------------


async def test_a_desk_without_auth_lets_nobody_write(database: Database) -> None:
    # Even with a database: an open Desk can't tell who is asking.
    store = InvestigationStore(database, SCENARIO)
    async with running_desk(failing_disk(), store=store) as url:
        response = await post(url, a_report())
    assert response.status_code == 501
    assert "runs without auth" in response.json()["detail"]
    assert rows(database, "investigations") == []


async def test_a_desk_without_a_database_says_so_and_its_tools_work() -> None:
    async with running_desk_with_auth(failing_disk()) as (url, issuer):
        assert (await post(url, a_report())).status_code == 401
        # With `lab:read` alone, because without storage nothing advertises the other.
        response = await post(url, a_report(), issuer.token())
        assert response.status_code == 501
        assert response.json() == {
            "detail": "This Desk doesn't store Investigations: DESK_DATABASE_URL is not set."
        }
        async with Client(url, auth=BearerAuth(issuer.token())) as client:
            assert (await client.call_tool("list_hosts", {})).is_error is False


async def test_the_scope_is_advertised_only_when_there_is_storage(
    desk: tuple[str, FakeIssuer],
) -> None:
    # AuthKit fails a login that asks for a scope it doesn't have yet, so a Desk
    # deployed before its storage is set up must not ask for this one.
    async def advertised(url: str) -> list[str]:
        path = "/.well-known/oauth-protected-resource/mcp"
        async with httpx2.AsyncClient() as client:
            return (await client.get(url.replace("/mcp", path))).json()["scopes_supported"]

    assert await advertised(desk[0]) == [LAB_READ, INVESTIGATIONS_WRITE]
    async with running_desk_with_auth(failing_disk()) as (url, _):
        assert await advertised(url) == [LAB_READ]


# --- Sending it twice --------------------------------------------------------------------


async def test_a_retry_is_stored_once_and_gets_the_same_answer(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    body = json.dumps(a_report()).encode()
    first = await post(url, body, issuer.token(scope=BOTH))
    again = await post(url, body, issuer.token(scope=BOTH))
    assert (first.status_code, again.status_code) == (201, 200)
    assert first.json() == again.json()
    assert len(rows(database, "investigations")) == 1
    assert len(rows(database, "tool_calls")) == 1


async def test_the_same_report_sent_at_once_is_stored_once(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    body = json.dumps(a_report()).encode()
    token = issuer.token(scope=BOTH)
    answers: list[httpx2.Response] = []

    async def send() -> None:
        answers.append(await post(url, body, token))

    async with anyio.create_task_group() as tasks:
        for _ in range(6):
            tasks.start_soon(send)
    assert sorted(answer.status_code for answer in answers) == [200] * 5 + [201]
    assert len({answer.text for answer in answers}) == 1
    assert len(rows(database, "investigations")) == 1


async def test_two_desks_storing_the_same_report_at_once_store_it_once(database: Database) -> None:
    # As while a deploy replaces one with the other. Only Postgres can sort it out.
    store = InvestigationStore(database, SCENARIO)
    report = InvestigationReport.model_validate_json(json.dumps(a_report()))
    results: list[Stored] = []

    async def save() -> None:
        results.append(await store.save(report, reported_by="user_1", sha256=b"same"))

    async with anyio.create_task_group() as tasks:
        for _ in range(6):
            tasks.start_soon(save)
    assert sorted(result.is_new for result in results) == [False] * 5 + [True]
    assert len({result.id for result in results}) == 1
    assert len(rows(database, "tool_calls")) == 1


async def test_reports_are_handled_one_at_a_time(
    desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Several large ones at once wouldn't fit in the machine's memory.
    url, issuer = desk
    save = InvestigationStore.save
    now = most = 0

    async def counted(self: InvestigationStore, *args: Any, **options: Any) -> Stored:
        nonlocal now, most
        now += 1
        most = max(most, now)
        await anyio.sleep(0.05)
        try:
            return await save(self, *args, **options)
        finally:
            now -= 1

    monkeypatch.setattr(InvestigationStore, "save", counted)
    async with anyio.create_task_group() as tasks:
        for _ in range(4):
            tasks.start_soon(post, url, a_report(), issuer.token(scope=BOTH))
    assert most == 1


async def test_another_report_with_the_same_id_is_refused_and_changes_nothing(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    report = a_report()
    await post(url, report, issuer.token(scope=BOTH))
    before = rows(database, "investigations")
    response = await post(url, {**report, "model": "other"}, issuer.token(scope=BOTH))
    assert response.status_code == 409
    assert rows(database, "investigations") == before


async def test_two_people_may_use_the_same_report_id(database: Database) -> None:
    # Otherwise one could find out, or take, another's.
    store = InvestigationStore(database, SCENARIO)
    async with running_desk_with_auth(failing_disk(), "user_1", "user_2", store=store) as (
        url,
        issuer,
    ):
        body = json.dumps(a_report()).encode()
        for user in ("user_1", "user_2"):
            answer = await post(url, body, issuer.token(sub=user, scope=BOTH))
            assert answer.status_code == 201
    assert [row["reported_by"] for row in rows(database, "investigations")] == ["user_1", "user_2"]


# --- The body is not trusted ---------------------------------------------------------------


def with_call(**changes: Any) -> dict[str, Any]:
    report = a_report()
    report["tool_calls"][0] |= changes
    return report


def with_time(**changes: Any) -> dict[str, Any]:
    report = a_report()
    report["time_to_diagnose"] |= changes
    return report


def without(field: str) -> dict[str, Any]:
    report = a_report()
    del report[field]
    return report


BAD_REPORTS: dict[str, Callable[[], bytes | dict[str, Any]]] = {
    "nothing": lambda: b"",
    "not JSON": lambda: b"{",
    "not UTF-8": lambda: b'{"version": "\xff"}',
    "a list": lambda: b"[]",
    "nested too deep": lambda: b"[" * 40_000,
    "arguments nested too deep": lambda: (
        json.dumps(a_report())
        .replace('"arguments": {}', '"arguments": {"a": ' + "[" * 5000 + "]" * 5000 + "}")
        .encode()
    ),
    "no version": lambda: without("version"),
    "no report id": lambda: without("report_id"),
    "a report id that is no UUID": lambda: a_report(report_id="1"),
    "an extra field": lambda: a_report(note="hello"),
    "an extra field in a tool call": lambda: with_call(note="hello"),
    "a number as text": lambda: with_call(seconds="1"),
    "a flag as a number": lambda: with_call(is_error=1),
    "a negative time": lambda: with_call(seconds=-1),
    "an endless time": lambda: json.dumps(with_call(seconds=0.5)).replace("0.5", "1e999").encode(),
    "an endless argument": lambda: (
        json.dumps(with_call(arguments={"a": 0.5})).replace("0.5", "1e999").encode()
    ),
    "NaN": lambda: json.dumps(with_call(seconds=float("nan"))).encode(),
    "negative tokens": lambda: with_time(
        tokens={"uncached_input": -1, "cache_write": 0, "cache_read": 0, "output": 0}
    ),
    "a negative cost": lambda: with_time(cost_usd="-1"),
    "a cost left out": lambda: (
        with_time()
        | {
            "time_to_diagnose": {
                k: v for k, v in with_time()["time_to_diagnose"].items() if k != "cost_usd"
            }
        }
    ),
    "a cost that is no number": lambda: with_time(cost_usd="NaN"),
    "another number of tool calls": lambda: with_time(tool_calls=2),
    "a Finding and a failure": lambda: a_report(failure="also this"),
    "neither a Finding nor a failure": lambda: a_report(finding=None),
    "a NUL in text": lambda: with_call(result="a\x00b"),
    "a NUL in an argument": lambda: with_call(arguments={"a": ["b\x00"]}),
    "a NUL in an argument's name": lambda: with_call(arguments={"a\x00": 1}),
    "half a character": lambda: with_call(result="\ud800"),
    "too many tool calls": lambda: a_report(tool_calls=a_report()["tool_calls"] * 1001),
    "two remarks in one turn": lambda: a_report(remarks=[{"turn": 1, "text": "a"}] * 2),
    "remarks out of order": lambda: a_report(
        remarks=[{"turn": 2, "text": "a"}, {"turn": 1, "text": "b"}]
    ),
    "a NUL in a remark": lambda: a_report(remarks=[{"turn": 1, "text": "a\x00"}]),
    "tool calls out of order": lambda: a_report(
        tool_calls=[a_report()["tool_calls"][0] | {"turn": turn} for turn in (2, 1)],
        time_to_diagnose={**a_report()["time_to_diagnose"], "tool_calls": 2},
    ),
    "no remarks field": lambda: without("remarks"),
    "too much evidence": lambda: a_report(
        finding={"evidence": ["x"] * 201, "diagnosis": "y", "recommended_actions": []}
    ),
    "a time without a zone": lambda: a_report(
        incident={**a_report()["incident"], "fired_at": "2026-12-01T01:30:00"}
    ),
}


@pytest.mark.parametrize("kind", BAD_REPORTS)
async def test_a_report_that_is_not_right_is_a_422_and_not_stored(
    kind: str, desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    response = await post(url, BAD_REPORTS[kind](), issuer.token(scope=BOTH))
    assert response.status_code == 422, response.text
    assert response.json()["detail"].startswith("Not a valid report: ")
    assert len(response.text) < 2000
    assert rows(database, "investigations") == []


async def test_another_version_is_named_as_the_problem(desk: tuple[str, FakeIssuer]) -> None:
    url, issuer = desk
    response = await post(url, a_report(version=2, new_field=1), issuer.token(scope=BOTH))
    assert response.status_code == 422
    assert "this Desk reads version 1 of the report" in response.text


@pytest.mark.parametrize("change", [{"id": "INC-9"}, {"summary": "something else"}])
async def test_an_incident_this_desk_does_not_have_is_refused(
    change: dict[str, str], desk: tuple[str, FakeIssuer], database: Database
) -> None:
    # As when the Desk was deployed with another Scenario during the Investigation.
    url, issuer = desk
    report = a_report()
    response = await post(
        url, {**report, "incident": report["incident"] | change}, issuer.token(scope=BOTH)
    )
    assert response.status_code == 409
    assert rows(database, "investigations") == []


async def test_the_answers_never_name_the_scenario(desk: tuple[str, FakeIssuer]) -> None:
    url, issuer = desk
    token = issuer.token(scope=BOTH)
    report = a_report()
    answers = [
        await post(url, report, token),
        await post(url, report | {"model": "other"}, token),
        await post(url, a_report(scenario="x"), token),
        await post(url, report | {"incident": report["incident"] | {"id": "x"}}, token),
        await post(url, report),
    ]
    assert [answer.status_code for answer in answers] == [201, 409, 422, 409, 401]
    assert set(answers[0].json()) == {"id"}
    UUID(answers[0].json()["id"])
    for answer in answers:
        assert "disk" not in f"{answer.text} {answer.headers}".lower()


# --- Size -----------------------------------------------------------------------------------


@pytest.mark.parametrize("declared", [True, False])
async def test_a_body_that_is_too_large_is_refused_before_it_is_all_read(
    declared: bool, desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(investigation_routes, "MAX_REPORT_BYTES", 1000)
    url, issuer = desk

    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(20):
            yield b" " * 1000

    async with httpx2.AsyncClient(timeout=20) as client:
        response = await client.post(
            url.replace("/mcp", "/investigations"),
            content=b" " * 20_000 if declared else chunks(),
            headers={"Authorization": f"Bearer {issuer.token(scope=BOTH)}"},
        )
    assert response.status_code == 413


@pytest.mark.parametrize("values", ["[]", "{}", "1"])
async def test_a_body_of_countless_tiny_values_is_refused_unread(
    values: str, desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Small enough to pass as a body, and many times larger once it is parsed.
    def refuse(*_: object) -> None:
        raise AssertionError("parsed it")

    monkeypatch.setattr(investigation_routes.InvestigationReport, "model_validate_json", refuse)
    url, issuer = desk
    body = b"[" + b",".join([values.encode()] * 60_000) + b"]"
    assert (await post(url, body, issuer.token(scope=BOTH))).status_code == 413


def test_what_is_inside_a_string_is_not_counted_as_values() -> None:
    # A tool's result is JSON in a string, so it is full of quotes and commas.
    result = json.dumps([{"a": 'x"\\', "b": [1, 2]}] * 30_000)
    assert not has_too_many_values(json.dumps(with_call(result=result)).encode())


@pytest.mark.parametrize("piece", [b'"', b'\\"', b"\\", b'"\\'])
def test_counting_takes_no_longer_on_a_body_made_for_it(piece: bytes) -> None:
    body = piece * (MAX_REPORT_BYTES // len(piece))
    started = time.monotonic()
    has_too_many_values(body)
    assert time.monotonic() - started < 5


async def test_countless_mistakes_are_counted_and_not_listed(desk: tuple[str, FakeIssuer]) -> None:
    url, issuer = desk
    extra = {f"field_{number}": 1 for number in range(1000)}
    response = await post(url, a_report(**extra), issuer.token(scope=BOTH))
    assert response.status_code == 422
    assert response.json()["detail"] == "Not a valid report: 1000 fields are wrong"


async def test_the_largest_report_allowed_is_stored(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    report = a_report()
    call = report["tool_calls"][0] | {"result": "x" * 60_000}
    report["tool_calls"] = [call] * 60
    report["time_to_diagnose"]["tool_calls"] = 60
    assert 3_000_000 < len(json.dumps(report)) < MAX_REPORT_BYTES
    assert (await post(url, report, issuer.token(scope=BOTH))).status_code == 201
    assert len(rows(database, "tool_calls")) == 60


@pytest.mark.parametrize("why", ["no auth", "no token", "no scope"])
async def test_a_refusal_reaches_a_client_that_is_still_sending(
    why: str, desk: tuple[str, FakeIssuer]
) -> None:
    # A server that hangs up on a large body can take its own answer with it.
    url, issuer = desk
    body = b" " * (MAX_REPORT_BYTES - 1)
    if why == "no auth":
        async with running_desk(failing_disk()) as open_url:
            assert (await post(open_url, body)).status_code == 501
    else:
        token = issuer.token(scope=LAB_READ) if why == "no scope" else None
        assert (await post(url, body, token)).status_code == (403 if token else 401)


@pytest.mark.parametrize("sends", [b"{", b""])
async def test_a_stalled_report_does_not_hold_up_the_next(
    sends: bytes, desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(investigation_routes, "STALL_TIMEOUT_SECONDS", 0.5)
    url, issuer = desk
    token = issuer.token(scope=BOTH)
    stalled = anyio.Event()

    async def half_a_body() -> AsyncIterator[bytes]:
        if sends:
            yield sends
        # Long enough for the Desk to be reading it.
        await anyio.sleep(0.1)
        stalled.set()
        await anyio.sleep(8)
        yield b"}"

    async def stall() -> None:
        async with httpx2.AsyncClient(timeout=20) as client:
            headers = {"Authorization": f"Bearer {token}"}
            address = url.replace("/mcp", "/investigations")
            await client.post(address, content=half_a_body(), headers=headers)

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(stall)
        await stalled.wait()
        started = time.monotonic()
        assert (await post(url, a_report(), token)).status_code == 201
        # Not READ_TIMEOUT_SECONDS, which is 30.
        assert time.monotonic() - started < 5
        tasks.cancel_scope.cancel()


async def test_a_slow_report_that_keeps_coming_is_stored(
    desk: tuple[str, FakeIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(investigation_routes, "STALL_TIMEOUT_SECONDS", 0.6)
    url, issuer = desk
    body = json.dumps(a_report()).encode()

    async def slowly() -> AsyncIterator[bytes]:
        size = len(body) // 5 + 1
        for start in range(0, len(body), size):
            await anyio.sleep(0.2)
            yield body[start : start + size]

    async with httpx2.AsyncClient(timeout=20) as client:
        response = await client.post(
            url.replace("/mcp", "/investigations"),
            content=slowly(),
            headers={"Authorization": f"Bearer {issuer.token(scope=BOTH)}"},
        )
    assert response.status_code == 201


# --- A database that isn't there ----------------------------------------------------------------


async def test_a_database_that_is_down_is_a_503_that_gives_nothing_away(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.DEBUG, scenario=SCENARIO)
    # The safety net would hide a leak in what is meant to be the guarantee.
    monkeypatch.setattr(logs, "_mask", str)
    broken = Database("postgresql://owner:hidden-word@127.0.0.1:1/desk")
    store = InvestigationStore(broken, SCENARIO)
    async with running_desk_with_auth(failing_disk(), store=store) as (url, issuer):
        response = await post(url, a_report(), issuer.token(scope=BOTH))
        assert response.status_code == 503
        # Nothing else needs it: the tools and the health check go on working.
        async with httpx2.AsyncClient() as client:
            assert (await client.get(url.replace("/mcp", "/health"))).json() == {"status": "ok"}
        async with Client(url, auth=BearerAuth(issuer.token())) as client:
            assert (await client.call_tool("list_hosts", {})).is_error is False
    captured = capfd.readouterr()
    lines = log_lines(captured.err)
    (why,) = (line for line in lines if line["event"] == "storage not available")
    assert why["reason"].startswith("OperationalError")
    (request,) = (line for line in lines if line.get("path") == "/investigations")
    assert (request["status"], request["reason"]) == (503, "storage not available")
    shown = f"{response.text} {captured.out} {captured.err} {store!r}"
    for secret in ("hidden-word", "owner", *issuer.secrets):
        assert secret not in shown


async def test_the_log_never_has_the_report_or_the_token(
    monkeypatch: pytest.MonkeyPatch, database: Database, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.DEBUG, scenario=SCENARIO)
    monkeypatch.setattr(logs, "_mask", str)
    store = InvestigationStore(database, SCENARIO)
    marker = "marker-from-the-report"
    async with running_desk_with_auth(failing_disk(), store=store) as (url, issuer):
        token = issuer.token(scope=BOTH)
        stored = await post(url, a_report() | {"model": marker}, token)
        invalid = await post(url, a_report() | {marker: marker, "model": [marker]}, token)
        no_scope = await post(url, a_report() | {"model": marker}, issuer.token())
    assert [stored.status_code, invalid.status_code, no_scope.status_code] == [201, 422, 403]
    error = capfd.readouterr().err
    requests = [line for line in log_lines(error) if line.get("path") == "/investigations"]
    assert [line["status"] for line in requests] == [201, 422, 403]
    assert requests[-1]["reason"] == "insufficient scope"
    for secret in (marker, *issuer.secrets):
        assert secret not in error


async def test_a_database_without_the_schema_is_a_503(empty_database: Database) -> None:
    store = InvestigationStore(empty_database, SCENARIO)
    async with running_desk_with_auth(failing_disk(), store=store) as (url, issuer):
        assert (await post(url, a_report(), issuer.token(scope=BOTH))).status_code == 503


async def test_a_slow_database_does_not_hold_up_the_desk(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    url, issuer = desk
    with database.connect() as blocker:
        blocker.execute("LOCK TABLE investigations")
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(post, url, a_report(), issuer.token(scope=BOTH))
            await anyio.sleep(0.3)
            with anyio.fail_after(2):
                async with httpx2.AsyncClient() as client:
                    assert (await client.get(url.replace("/mcp", "/health"))).status_code == 200
            blocker.rollback()
    assert len(rows(database, "investigations")) == 1


async def test_half_a_report_is_never_stored(
    desk: tuple[str, FakeIssuer], database: Database
) -> None:
    with database.connect() as connection:
        connection.execute("ALTER TABLE tool_calls ADD CHECK (name <> 'get_incident')")
    url, issuer = desk
    assert (await post(url, a_report(), issuer.token(scope=BOTH))).status_code == 503
    assert rows(database, "investigations") == []


# --- ADR-0002: no tool writes ---------------------------------------------------------------------


async def test_storage_adds_no_tool_and_no_tool_writes(
    desk: tuple[str, FakeIssuer], database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, issuer = desk

    def refuse(self: Database) -> None:
        raise AssertionError("a tool reached for the database")

    monkeypatch.setattr(Database, "connect_async", refuse)
    # With the scope for writing too, so that isn't what stops them.
    async with Client(url, auth=BearerAuth(issuer.token(scope=BOTH))) as client:
        tools = (await client.list_tools()).tools
        assert {tool.name for tool in tools} == set(CALLS)
        for tool in tools:
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert (await client.call_tool(tool.name, CALLS[tool.name])).is_error is False
    assert rows(database, "investigations") == []


def test_psycopg_is_not_what_the_desk_answers_with() -> None:
    # `describe` is the only way its errors leave the package.
    error = psycopg.OperationalError('connection to server at "db.example", user "owner" failed')
    assert "example" not in investigation_routes.describe(error)
