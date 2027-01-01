"""The public replay pages: what they show, what they must never show, and to whom."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import random
import re
import socket
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from decimal import Decimal
from html.parser import HTMLParser
from itertools import pairwise
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import anthropic
import anyio
import httpx2
import psycopg
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth, OAuthError
from mcp.shared.exceptions import ConnectionClosedError, MCPError
from starlette.types import Receive, Scope, Send

from ops_desk import logs
from ops_desk.desk import investigation_reader, replay_pages, replay_view, slow_readers
from ops_desk.desk.app import create_app
from ops_desk.desk.database import Database
from ops_desk.desk.investigation_reader import InvestigationReader
from ops_desk.desk.investigation_report import InvestigationReport
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.desk.migrate import migrate
from ops_desk.desk.replay_view import SENTENCES, cost, duration
from ops_desk.desk.scenario_labels import SCENARIO_NUMBERS, UNLISTED, public_label
from ops_desk.desk.slow_readers import DropsSlowReaders
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES
from ops_desk.lab.scenario import packaged_scenarios
from ops_desk.oncall.claude import ClaudeModel
from ops_desk.oncall.desk_client import DeskConnection, connect_to_desk
from ops_desk.oncall.desk_login import DeskLogin
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import ToolSpec
from tests.helpers import log_lines, running_desk, running_desk_with_auth
from tests.replay_demo import EXAMPLES, SCRIPTED, store_all
from tests.serving import free_port, serving
from tests.test_desk_auth import CALLS
from tests.test_investigations import SCENARIO, a_report, failing_disk, rows
from tests.throwaway_postgres import new_database

pytestmark = pytest.mark.anyio

UNKNOWN = "/replay/00000000-0000-4000-8000-000000000000"
NO_DATABASE_HERE = Database("postgresql://owner:hidden-word@127.0.0.1:1/desk")


@asynccontextmanager
async def visiting(
    database: Database | None, headers: dict[str, str] | None = None
) -> AsyncGenerator[httpx2.AsyncClient]:
    """Anybody's browser: no token, on a Desk with this database."""
    store = InvestigationStore(database, SCENARIO) if database else None
    transport = httpx2.ASGITransport(create_app(failing_disk(), store=store))
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://desk.example", headers=headers, timeout=30
    ) as client:
        yield client


async def stored(
    database: Database, scenario: str = SCENARIO, by: str = "user_1", **changes: Any
) -> str:
    """Store a report, changed like this, and return the address of its page."""
    report = a_report(**changes)
    calls = report["tool_calls"]
    report["time_to_diagnose"]["tool_calls"] = len(calls)
    saved = await InvestigationStore(database, scenario).save(
        InvestigationReport.model_validate_json(json.dumps(report)), reported_by=by, sha256=b"x"
    )
    return f"/replay/{saved.id}"


def a_call(turn: int = 1, **changes: Any) -> dict[str, Any]:
    return {
        "turn": turn,
        "name": "list_hosts",
        "arguments": {},
        "result": "{}",
        "is_error": False,
        "seconds": 0.1,
        **changes,
    }


class Html(HTMLParser):
    """Every tag, every attribute and the text of each `<pre>`, as a browser would read them."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str]] = []
        self.results: list[str] = []
        self.words: list[str] = []
        self._open: list[str] = []
        self.feed(page)
        self.text = " ".join(" ".join(self.words).split())
        # A browser drops one newline right after <pre>.
        self.results = [result.removeprefix("\n") for result in self.results]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes += [(name, value or "") for name, value in attrs]
        self._open.append(tag)
        if tag == "pre":
            self.results.append("")

    def handle_endtag(self, tag: str) -> None:
        while self._open and self._open.pop() != tag:
            pass

    def handle_data(self, data: str) -> None:
        if "pre" in self._open:
            self.results[-1] += data
        elif "style" not in self._open:
            self.words.append(data)

    @property
    def links(self) -> list[str]:
        return [value for name, value in self.attributes if name == "href"]


@pytest.fixture(scope="module")
def examples(postgres_server: str) -> Iterator[Database]:
    """The Investigations of `tests/replay_demo.py`, stored the way the agent does it."""
    with new_database(postgres_server) as database:
        migrate(database)
        asyncio.run(store_all(database))
        yield database


async def every_address(client: httpx2.AsyncClient) -> list[str]:
    """The list, and each page and plain text that it leads to."""
    found = ["/replay"]
    for path in found:
        response = await client.get(path)
        if response.headers["Content-Type"].startswith("text/html"):
            links = [link for link in Html(response.text).links if link.startswith("/")]
            found += [link for link in dict.fromkeys(links) if link not in found]
    return found


# --- What they show ------------------------------------------------------------------


async def test_the_list_shows_each_investigation(examples: Database) -> None:
    async with visiting(examples) as client:
        response = await client.get("/replay")
    assert response.status_code == 200
    page = Html(response.text)
    details = [link for link in page.links if link.startswith("/replay/")]
    newest_first = [str(row["id"]) for row in reversed(rows(examples, "investigations"))]
    assert details == [f"/replay/{stored_id}" for stored_id in newest_first]
    # The first in the list: Scenario, Incident, outcome and Time to diagnose.
    assert "Scenario 5 · Incident INC-1 pve-3 disk I/O latency above 200 ms" in page.text
    assert "Finding written Scripted, not a live run The disk sda in pve-3 is failing." in page.text
    assert "Time to diagnose Tool calls 6 Wall time" in page.text
    assert "Tokens 26,479 Cost $0.043" in page.text
    assert (
        "No Finding Scripted, not a live run It ended early. The agent couldn't reach the model API."
        in page.text
    )
    assert "Tokens 4,363 Cost unknown" in page.text


async def test_a_page_shows_every_tool_call_in_order_with_arguments_and_result(
    examples: Database,
) -> None:
    every_call = rows(examples, "tool_calls")
    async with visiting(examples) as client:
        for row in rows(examples, "investigations"):
            address = f"/replay/{row['id']}"
            page = Html((await client.get(address)).text)
            calls = [call for call in every_call if call["investigation_id"] == row["id"]]
            assert len(calls) == len(page.results) >= 3
            at = 0
            for call, shown in zip(calls, page.results, strict=True):
                given = ", ".join(f"{k}={json.dumps(v)}" for k, v in call["arguments"].items())
                # From where the last one was, so this checks the order too.
                at = page.text.index(f"{call['name']}({given})", at) + 1
                # Laid out differently, so compare what matters: every value is there.
                values = re.findall(r'(?<=:)(?:"[^"]*"|-?[\d.]+)', call["result"])
                if call["name"] not in ("get_metric_series", "search_logs"):
                    assert all(value in shown for value in values)
                else:
                    points = json.loads(call["result"])
                    items = points.get("points") or points["lines"]
                    for item in items:
                        what = f"{item['value']:g}" if "value" in item else item["message"]
                        when = item["at"].replace("T", " ").removesuffix("Z")
                        assert re.search(f"^{when}  .*{re.escape(what)}$", shown, re.MULTILINE)
                # And the exact text is one click away.
                exact = f"{address}/tool-calls/{call['position']}"
                assert exact in page.links
                answer = await client.get(exact)
                assert answer.headers["Content-Type"] == "text/plain; charset=utf-8"
                assert answer.text.endswith(f"\n\n{call['result']}")
                assert answer.text.startswith(f"{call['name']} {{")


async def test_a_page_tells_the_whole_story(examples: Database) -> None:
    async with visiting(examples) as client:
        newest = f"/replay/{rows(examples, 'investigations')[-1]['id']}"
        page = Html((await client.get(newest)).text)
        wrong_turn = Html(
            (await client.get(f"/replay/{rows(examples, 'investigations')[2]['id']}")).text
        )
    in_order = [
        "Scenario 5 · Incident INC-1",
        "This Incident, about pve-3 , fired at 1 Dec 2026, 01:30 UTC",
        "Time to diagnose Tool calls 6 Wall time",
        f"Model: {SCRIPTED}. 25,309 input tokens, 1,170 output.",
        "Finding The disk sda in pve-3 is failing.",
        "Evidence Disk I/O latency",
        "Recommended actions Check that the latest backups",
        "Is it right? This page doesn’t say.",
        "How the agent investigated",
        "Read the Incident",
        # A Remark comes before the tool calls of its turn.
        "Latency on one host.",
        "Read disk_io_latency_ms for pve-3",
        "49 samples in milliseconds: lowest 5, highest 308.3, last 308.3",
        "Searched the logs of pve-3",
        "It climbs steadily",
        "Read disk_reallocated_sectors for pve-3",
        "Then the agent wrote the Finding",
    ]
    at = 0
    for part in in_order:
        assert part in page.text[at:], part
        at = page.text.index(part, at)
    assert "It failed. Error executing tool get_host: host 'auth' is not modeled" in wrong_turn.text


async def test_a_page_reads_well_without_remarks_and_without_a_finding(examples: Database) -> None:
    async with visiting(examples) as client:
        failed, no_remarks = [
            Html((await client.get(f"/replay/{row['id']}")).text)
            for row in rows(examples, "investigations")[:2]
        ]
    assert "Remarks" not in no_remarks.text
    assert "blockquote" not in no_remarks.tags
    assert "None: the agent recommends no action." in no_remarks.text
    assert "No Finding The Investigation ended before the agent could" in failed.text
    assert "Why: The agent couldn't reach the model API." in failed.text
    assert "The Investigation ended here, without a Finding" in failed.text


async def test_an_investigation_that_did_nothing_and_one_that_hit_its_limit(
    database: Database,
) -> None:
    spent = a_report()["time_to_diagnose"]
    nothing = await stored(
        database, tool_calls=[], finding=None, failure="no", time_to_diagnose=spent
    )
    limit = await stored(
        database, max_tool_calls=1, remarks=[{"turn": 1, "text": "Out of tool calls."}]
    )
    async with visiting(database) as client:
        assert "before the first tool call" in (await client.get(nothing)).text
        page = Html((await client.get(limit)).text).text
    assert "used all 1 tool calls it was allowed" in page
    assert page.index("Out of tool calls.") > page.index("Read the Incident")


async def test_there_may_be_nothing_to_show_yet(database: Database) -> None:
    async with visiting(database) as client:
        response = await client.get("/replay")
    assert response.status_code == 200
    assert "No Investigations are stored yet." in response.text


async def test_the_list_comes_in_pages(database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (investigation_reader, replay_pages):
        monkeypatch.setattr(module, "PAGE_SIZE", 2)
    addresses = [await stored(database) for _ in range(5)]
    seen: list[str] = []
    path: str | None = "/replay"
    async with visiting(database) as client:
        while path:
            links = Html((await client.get(path)).text).links
            seen += [link for link in links if link.startswith("/replay/")]
            number = len(seen) // 2 + len(seen) % 2
            older = f"/replay?page={number + 1}"
            path = older if older in links else None
        assert seen == addresses[::-1]
        for page in ("4", "0", "-1", "01", "x", "501", "9" * 30, ""):
            assert (await client.get("/replay", params={"page": page})).status_code == 404


async def test_a_chart_of_zeros_has_one_zero_on_its_scale(database: Database) -> None:
    def a_chart(*values: float) -> dict[str, Any]:
        points = [
            {"at": f"2026-12-01T0{hour}:00:00Z", "value": value}
            for hour, value in enumerate(values)
        ]
        series = {
            "subject": "nas-1",
            "metric": "disk_pending_sectors",
            "unit": "sectors",
            "start": points[0]["at"],
            "end": points[-1]["at"],
            "points": points,
        }
        return a_call(name="get_metric_series", result=json.dumps(series))

    address = await stored(database, tool_calls=[a_chart(0, 0, 0), a_chart(0, 2, 3)])
    async with visiting(database) as client:
        page = (await client.get(address)).text
    scales = re.findall(r'<div class="scale"[^>]*><span>(.*?)</span><span>(.*?)</span>', page)
    # The line is along the bottom, so a zero at the top as well would be wrong.
    assert scales == [("", "0"), ("3", "0")]


# --- What they must never show ---------------------------------------------------------


def test_every_packaged_scenario_has_a_label_of_its_own() -> None:
    # A new one without a label fails here. On a page it would be an unlisted one.
    assert set(SCENARIO_NUMBERS) == set(packaged_scenarios())
    assert sorted(SCENARIO_NUMBERS.values()) == list(range(1, len(SCENARIO_NUMBERS) + 1))
    assert public_label("my-failing-disk") == UNLISTED


async def test_no_answer_names_the_scenario(examples: Database, database: Database) -> None:
    names = {*packaged_scenarios(), *KNOWN_FAULT_TYPES} - {"base"}
    unlisted = await stored(database, scenario="somebodys-failing-disk")
    answers: list[httpx2.Response] = []
    async with visiting(examples) as client:
        for address in [*await every_address(client), UNKNOWN, "/replay/x", "/replay?page=9"]:
            answers.append(await client.get(address))
        answers.append(await client.post("/replay"))
    async with visiting(database) as client:
        answers += [await client.get(unlisted), await client.get("/replay")]
    async with visiting(NO_DATABASE_HERE) as client:
        answers.append(await client.get("/replay"))
    assert len(answers) > len(EXAMPLES) * 4
    for answer in answers:
        everything = f"{answer.url} {answer.headers} {answer.text}".lower()
        for name in names:
            assert name not in everything
            assert name.replace("-", "_") not in everything
    assert UNLISTED in answers[-2].text
    assert UNLISTED in answers[-3].text


PERSONAL = (
    "(org: 6f1c9a52-0000-4000-8000-000000000000, model: x)",
    "/mnt/data/jane/key",
    r"\\srv\jane",
    "user_01JABCDEFGHJKMNPQRSTVWXYZ0",
    "https://their-desk.example/mcp",
    "/home/jane/.local/state/ops-desk",
)


async def test_no_answer_quotes_an_error_that_could_name_a_person(database: Database) -> None:
    who = "user_01JABCDEFGHJKMNPQRSTVWXYZ0"
    for start in (
        "",
        "the model API answered 429: ",
        "the Desk at https://their-desk.example/mcp ",
    ):
        text = f"{start}{' '.join(PERSONAL)}"
        # A tool call that ended the Investigation has the same text.
        call = a_call(result=text, is_error=True)
        await stored(database, by=who, finding=None, failure=text, tool_calls=[call])
    async with visiting(database) as client:
        texts = [(await client.get(address)).text for address in await every_address(client)]
        for row in rows(database, "investigations"):
            texts.append((await client.get(f"/replay/{row['id']}/tool-calls/1")).text)
    assert len(texts) == 7
    for text in texts:
        for part in (*PERSONAL, "jane", "6f1c9a52", "their-desk", who[:12]):
            assert part not in text
    report_ids = [str(row["report_id"]) for row in rows(database, "investigations")]
    assert not any(report_id in text for report_id in report_ids for text in texts)


async def real_failures() -> dict[str, str]:
    """Failures as the agent itself writes them, by what the page says instead.

    From its code, not copied: this fails if the agent's wording changes and the pages
    no longer recognise it.
    """
    found: dict[str, str] = {}

    async def stopped(expected: str, run: Callable[[], Awaitable[object]]) -> None:
        with pytest.raises(InvestigationStoppedError) as error:
            await run()
        found[str(error.value)] = expected

    class Refusing:
        """An MCP client whose every call fails like this."""

        def __init__(self, error: Exception) -> None:
            self._error = error

        async def call_tool(self, *_: object) -> None:
            raise self._error

    login = DeskLogin(auth=BearerAuth("a-token"))
    url = "https://their-desk.example/mcp"
    spec = (ToolSpec("list_hosts", "", {}),)
    for expected, error in (
        ("The Desk stopped answering.", ConnectionClosedError(-32000, "gone")),
        ("The agent's login to the Desk stopped working.", OAuthError("user_01 in /home/jane")),
        ("The Desk refused the agent's login.", MCPError(-32001, "user_01", {"status": 403})),
        ("The Desk stopped answering.", MCPError(-32603, "crashed")),
    ):
        desk = DeskConnection(cast(Client, Refusing(error)), url, spec, login)
        await stopped(expected, lambda desk=desk: desk.call("list_hosts", {}))

    request = httpx2.Request("POST", "https://api.example")

    def answered(status: int) -> httpx2.Response:
        return httpx2.Response(status, request=request)

    settings = "The model API didn't accept the agent's settings."
    for expected, error in (
        ("The agent couldn't reach the model API.", anthropic.APIConnectionError(request=request)),
        (
            "The model API's rate limit stopped the agent.",
            anthropic.RateLimitError("org 6f1c", response=answered(429), body=None),
        ),
        (
            "The model API failed or refused the agent's request.",
            anthropic.InternalServerError("org 6f1c", response=answered(500), body=None),
        ),
        (settings, anthropic.AuthenticationError("no", response=answered(401), body=None)),
        (settings, anthropic.NotFoundError("no", response=answered(404), body=None)),
        ("The model API sent an answer that the agent couldn't read.", ValueError("not JSON")),
    ):
        async with ClaudeModel("a-model", "a-key") as model:
            conversation: Any = model.start(system="", tools=(), output_schema={})

            async def failing(error: Exception = error, **_: object) -> None:
                raise error

            conversation._client = SimpleNamespace(messages=SimpleNamespace(create=failing))
            await stopped(expected, lambda talk=conversation: talk.send(text="hello"))
    return found


async def test_the_pages_know_the_errors_the_agent_really_writes() -> None:
    failures = await real_failures()
    assert len(failures) == 10
    for failure, shown in failures.items():
        assert investigation_reader.public_failure(failure) == shown, failure
    assert (
        investigation_reader.public_failure("anything else") == investigation_reader.OTHER_FAILURE
    )


async def test_the_pages_know_the_errors_the_desk_really_gives(database: Database) -> None:
    mistakes: list[tuple[str, dict[str, Any]]] = [
        ("get_host", {"name": "pve-1", "verbose": True}),
        ("get_host", {"name": "nowhere"}),
        ("get_host", {}),
        ("get_metric_series", {"subject": "pve-1", "metric": "nothing"}),
    ]
    calls: list[dict[str, Any]] = []
    async with running_desk(failing_disk()) as url, connect_to_desk(url) as desk:
        for name, arguments in [*mistakes, ("make_coffee", {})]:
            outcome = await desk.call(name, arguments)
            assert outcome.is_error
            calls.append(a_call(name=name, result=outcome.text, is_error=True))
    assert calls[0]["result"].startswith("get_host has no argument 'verbose'")
    address = await stored(database, tool_calls=calls)
    async with visiting(database) as client:
        assert Html((await client.get(address)).text).results == [c["result"] for c in calls]


async def test_an_error_that_does_not_fit_on_the_page_says_what_it_is(database: Database) -> None:
    ours = "get_host has no argument 'verbose'; its arguments: name"
    calls = [a_call(turn=n, result="x" * 60_000) for n in range(1, 6)]
    calls.append(a_call(turn=6, name="get_host", result=ours, is_error=True))
    calls.append(a_call(turn=7, name="get_host", result=" ".join(PERSONAL), is_error=True))
    failure = "couldn't reach the model API"
    calls.append(a_call(turn=8, name="get_host", result=failure, is_error=True))
    address = await stored(database, tool_calls=calls, max_tool_calls=1000)
    async with visiting(database) as client:
        page = Html((await client.get(address)).text)
        assert (await client.get(f"{address}/tool-calls/6")).text.endswith(ours)
    # The Desk's own has a link to it. The agent's have a sentence and no link.
    assert f"It failed. The result, {len(ours)} bytes , as plain text. It didn’t fit" in page.text
    assert [n for n in (6, 7, 8) if f"{address}/tool-calls/{n}" in page.links] == [6]
    assert page.text.count(investigation_reader.OTHER_ERROR) == 1
    assert "It failed. The agent couldn't reach the model API." in page.text
    assert "jane" not in page.text


async def test_the_desks_own_error_is_shown_as_the_agent_saw_it(database: Database) -> None:
    ours = "Error executing tool get_host: host 'auth' is not modeled in this Scenario"
    calls = [
        a_call(name="get_host", result=ours, is_error=True),
        a_call(
            name="make_coffee", result="There is no tool 'make_coffee'. Tools: a", is_error=True
        ),
        a_call(name="get_host", result="something else", is_error=True),
    ]
    address = await stored(database, tool_calls=calls)
    async with visiting(database) as client:
        page = Html((await client.get(address)).text)
        assert page.results == [ours, "There is no tool 'make_coffee'. Tools: a"]
        # Nothing claims to be exact for the third, which isn't shown.
        assert page.text.count("Exactly what the agent was given") == 2
        assert f"It failed. {investigation_reader.OTHER_ERROR}" in page.text
        hidden = (await client.get(f"{address}/tool-calls/3")).text
    assert hidden == f"get_host {{}}\n\n{investigation_reader.OTHER_ERROR}"


# --- Nothing stored is trusted --------------------------------------------------------------

HOSTILE = (
    "</pre></style><script>alert(1)</script><img src=x onerror=alert(1)>"
    '"\' onmouseover=alert(1) x=\'<a href="javascript:alert(1)">go</a> [go](javascript:alert(1))'
    " {{ 7 * 7 }} {% raw %} &lt;b&gt; <!-- \u202e"
)
TAGS = {
    *("html", "head", "meta", "title", "link", "style", "body", "header", "main", "footer"),
    *("section", "nav", "h1", "h2", "h3", "p", "a", "span", "strong", "time", "code", "pre"),
    *("dl", "dt", "dd", "div", "ul", "ol", "li", "blockquote", "details", "summary"),
    *("figure", "figcaption", "svg", "line", "polyline"),
}


async def test_stored_text_stays_text_wherever_it_is(database: Database) -> None:
    series: dict[str, Any] = {"start": "2026-12-01T00:00:00Z", "end": "2026-12-01T02:00:00Z"}
    series |= {"subject": HOSTILE, "metric": HOSTILE, "unit": HOSTILE}
    series["points"] = [{"at": series["start"], "value": 1}, {"at": series["end"], "value": 2}]
    line = {"at": series["start"], "subject": HOSTILE, "source": HOSTILE, "level": "error"}
    found = {"start": series["start"], "end": series["end"], "lines": [line | {"message": HOSTILE}]}
    name = HOSTILE[:200]
    calls = [
        a_call(name="get_metric_series", arguments={"metric": HOSTILE}, result=json.dumps(series)),
        a_call(name="search_logs", arguments={"text": HOSTILE}, result=json.dumps(found)),
        a_call(name=name, arguments={HOSTILE: [HOSTILE]}, result=HOSTILE),
        a_call(name="list_hosts", result=json.dumps({"result": [HOSTILE]})),
        a_call(name="no_such_tool", result=f"There is no tool '{HOSTILE}'", is_error=True),
    ]
    incident = {"id": name, "summary": HOSTILE, "fired_at": series["start"], "subject": HOSTILE}
    common: dict[str, Any] = {"incident": incident, "model": name, "tool_calls": calls}
    remarks = [{"turn": 1, "text": HOSTILE}, {"turn": 2, "text": HOSTILE}]
    finding = {k: [HOSTILE] for k in ("evidence", "recommended_actions")} | {"diagnosis": HOSTILE}
    good = await stored(database, **common, remarks=remarks, finding=finding)
    failed = await stored(database, **common, finding=None, failure=HOSTILE)
    async with visiting(database) as client:
        for address in ("/replay", good, failed):
            page = Html((await client.get(address)).text)
            assert "7 * 7" in page.text
            assert set(page.tags) <= TAGS
            assert not [name for name, _ in page.attributes if name.startswith("on")]
            assert "src" not in dict(page.attributes)
            for link in page.links:
                assert re.fullmatch(
                    r"/replay(/[0-9a-f-]{36}(/tool-calls/\d)?)?|#finding|data:image/svg\+xml,.*"
                    r"|https://github\.com/tcreight/ops-desk",
                    link,
                ), link
        # Not HTML, whatever is in it.
        exact = await client.get(f"{good}/tool-calls/3")
        assert exact.headers["Content-Type"] == "text/plain; charset=utf-8"
        assert exact.headers["X-Content-Type-Options"] == "nosniff"
        assert HOSTILE in exact.text


@pytest.mark.parametrize(
    "result",
    [
        "",
        "not JSON",
        "null",
        "[1, 2]",
        '"text"',
        "{}",
        '{"result": []}',
        '{"result": 5}',
        "[" * 20_000,
        '{"a": ' + "[" * 900 + "]" * 900 + "}",
        '{"a": ' + "9" * 5000 + "}",
        '{"subject": "a", "metric": "b"}',
        '{"start": "2026-12-01T00:00:00Z", "end": "2026-12-01T00:00:00Z", "lines": []}',
        *(
            json.dumps(
                {
                    "subject": "a",
                    "metric": "b",
                    "unit": "c",
                    "start": "2026-12-01T00:00:00Z",
                    "end": "2026-12-01T00:00:00Z",
                    "points": [{"at": at, "value": value} for at, value in points],
                }
            )
            for points in (
                [],
                [("2026-12-01T00:00:00Z", 1)],
                [("2026-12-01T00:00:00Z", 1)] * 2,
                [("2026-12-01T01:00:00Z", 1), ("2026-12-01T00:00:00Z", 2)],
                [("2026-12-01T00:00:00Z", -1.7e308), ("2026-12-01T01:00:00Z", 1.7e308)],
                [("2026-12-01T00:00:00Z", float("nan")), ("2026-12-01T01:00:00Z", 1)],
                [("2026-12-01T00:00:00Z", 0), ("2026-12-01T01:00:00Z", 0)],
            )
        ),
    ],
)
async def test_a_result_of_any_shape_has_a_page(result: str, database: Database) -> None:
    names = ("get_metric_series", "search_logs", "list_hosts", "get_host", "no_such_tool")
    address = await stored(
        database, tool_calls=[a_call(name=name, result=result) for name in names]
    )
    async with visiting(database) as client:
        response = await client.get(address)
    assert response.status_code == 200
    page = Html(response.text)
    assert len(page.results) == len(names)
    assert "nan" not in " ".join(value for name, value in page.attributes if name == "points")


@pytest.mark.parametrize("at", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"])
async def test_a_result_that_cannot_be_laid_out_is_shown_as_it_is(
    at: str, database: Database
) -> None:
    # A time that has no equivalent in UTC, and half of a character.
    line = {"at": at, "subject": "a", "source": "b", "level": "error", "message": "c"}
    series = {"subject": "a", "metric": "b", "unit": "c", "start": at, "end": at}
    series |= {"points": [{"at": at, "value": 1}]}
    results = [
        ("search_logs", json.dumps({"start": at, "end": at, "lines": [line]})),
        ("get_metric_series", json.dumps(series)),
        ("list_hosts", r'{"a":"\ud800"}'),
        ("list_hosts", r'{"result":["\ud800"]}'),
    ]
    address = await stored(database, tool_calls=[a_call(name=n, result=t) for n, t in results])
    async with visiting(database) as client:
        response = await client.get(address)
    assert response.status_code == 200
    assert Html(response.text).results == [text for _, text in results]


@pytest.mark.parametrize("at", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"])
def test_an_incident_time_that_postgres_could_not_give_back_is_refused(at: str) -> None:
    # Python can't read it from Postgres again, so its page could never be shown.
    report = a_report()
    report["incident"]["fired_at"] = at
    with pytest.raises(ValueError, match="fired_at"):
        InvestigationReport.model_validate_json(json.dumps(report))


async def test_an_unexpected_error_is_still_a_page_and_is_logged_without_its_text(
    database: Database, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO, scenario=SCENARIO)
    address = await stored(database)

    def broken(_: object) -> None:
        raise RuntimeError("hidden-word")

    monkeypatch.setattr(replay_view, "replay_view", broken)
    async with visiting(database) as client:
        response = await client.get(address)
        assert (await client.get("/replay")).status_code == 200
    assert response.status_code == 500
    assert "This page can’t be shown" in response.text
    for name, value in replay_pages.SECURITY_HEADERS.items():
        assert response.headers[name] == value
    assert response.headers["Cache-Control"] == "no-store"
    error = capfd.readouterr().err
    assert "hidden-word" not in error + response.text
    assert address.rpartition("/")[2] not in error
    (line,) = [line for line in log_lines(error) if line["event"] == "replay page failed"]
    assert line["exception"][0]["type"] == "builtins.RuntimeError"


async def test_a_scripted_investigation_says_so_at_the_top(
    examples: Database, database: Database
) -> None:
    await stored(database)
    async with visiting(examples) as client:
        scripted_list = Html((await client.get("/replay")).text).text
        address = f"/replay/{rows(examples, 'investigations')[-1]['id']}"
        page = Html((await client.get(address)).text).text
    assert scripted_list.count("Scripted, not a live run") == len(EXAMPLES)
    assert page.index("This is a scripted example, not a live run.") < page.index(
        "Time to diagnose"
    )
    async with visiting(database) as client:
        for address in await every_address(client):
            assert "cripted" not in Html((await client.get(address)).text).text


def test_every_tool_of_the_desk_has_a_sentence() -> None:
    assert set(SENTENCES) == set(CALLS)
    for tool, arguments in CALLS.items():
        # With what a call has, and with nothing at all, as after a mistake of the model's.
        assert SENTENCES[tool](arguments)
        assert SENTENCES[tool]({})


async def test_every_answer_has_the_security_headers(examples: Database) -> None:
    async with visiting(examples) as client:
        addresses = await every_address(client)
        answers = [await client.get(address) for address in [*addresses[:3], UNKNOWN, "/replay/"]]
        answers += [await client.post("/replay"), await client.get(f"{addresses[1]}/tool-calls/1")]
    async with visiting(None) as client:
        answers.append(await client.get("/replay"))
    async with visiting(NO_DATABASE_HERE) as client:
        answers.append(await client.get("/replay"))
    assert {answer.status_code for answer in answers} == {200, 404, 405, 501, 503}
    for answer in answers:
        for name, value in replay_pages.SECURITY_HEADERS.items():
            assert answer.headers[name] == value
        assert "set-cookie" not in answer.headers
    policy = answers[0].headers["Content-Security-Policy"]
    assert policy.startswith("default-src 'none';")
    assert "unsafe" not in policy
    # The browser drops the whole style sheet if this doesn't match.
    (style,) = re.findall(r"<style>(.*?)</style>", answers[0].text, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(style.encode()).digest()).decode()
    assert f"style-src 'sha256-{digest}'" in policy


# --- No writes, no login ---------------------------------------------------------------------


async def test_the_pages_need_no_login_and_only_read(examples: Database) -> None:
    tables = ("investigations", "tool_calls", "remarks")
    before = {table: rows(examples, table) for table in tables}
    store = InvestigationStore(examples, SCENARIO)
    # On a Desk that does ask for one everywhere else.
    async with (
        running_desk_with_auth(failing_disk(), store=store) as (url, _),
        httpx2.AsyncClient(base_url=url.removesuffix("/mcp"), timeout=30) as client,
    ):
        assert (await client.post("/mcp", json={})).status_code == 401
        assert (await client.post("/investigations", json={})).status_code == 401
        for address in await every_address(client):
            got = await client.get(address)
            assert got.status_code == 200
            head = await client.head(address)
            assert (head.status_code, head.content) == (200, b"")
            assert head.headers["Content-Type"] == got.headers["Content-Type"]
            for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS", "ANYTHING"):
                refused = await client.request(method, address, content=b"{}")
                assert refused.status_code == 405
                assert refused.headers["Allow"] == "GET, HEAD"
    assert {table: rows(examples, table) for table in tables} == before


async def test_postgres_itself_refuses_a_write_from_the_pages(
    examples: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with InvestigationReader(examples).reading() as cursor:
        await cursor.execute("SELECT count(*) AS n FROM investigations")
        assert (await cursor.fetchone()) == {"n": len(EXAMPLES)}
    for write in (
        "DELETE FROM investigations",
        "UPDATE investigations SET model = 'x'",
        "INSERT INTO remarks SELECT id, 9, 'x' FROM investigations",
        "CREATE TABLE extra ()",
        "TRUNCATE remarks",
    ):
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            async with InvestigationReader(examples).reading() as cursor:
                await cursor.execute(write.encode())
    # Nor can a query switch it off again.
    with pytest.raises(psycopg.errors.ActiveSqlTransaction):
        async with InvestigationReader(examples).reading() as cursor:
            await cursor.execute("SET TRANSACTION READ WRITE")

    # And every page goes through that, and connects in no other way.
    connections: list[psycopg.AsyncConnection] = []
    connect = Database.connect_async

    async def watched(self: Database) -> psycopg.AsyncConnection:
        connections.append(await connect(self))
        return connections[-1]

    monkeypatch.setattr(Database, "connect_async", watched)
    async with visiting(examples) as client:
        addresses = await every_address(client)
    # One for each, and one to learn which there are.
    assert len(connections) == len(addresses) + 1
    assert all(connection.read_only for connection in connections)


# --- A database that isn't there, and addresses that aren't either --------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/replay/",
        "/replay/x",
        "/replay/00000000-0000-4000-8000-00000000000",
        "/replay/00000000-0000-4000-8000-00000000000A",
        "/replay/{00000000-0000-4000-8000-000000000000}",
        "/replay/%00",
        "/replay/../health/x/y/z",
        f"{UNKNOWN}/tool-calls/0",
        f"{UNKNOWN}/tool-calls/1;",
        f"{UNKNOWN}/tool-calls/99999",
        f"{UNKNOWN}/anything",
    ],
)
async def test_an_address_that_cannot_be_right_is_a_404_without_asking_postgres(path: str) -> None:
    async with visiting(NO_DATABASE_HERE) as client:
        response = await client.get(path)
    assert response.status_code == 404
    if path.startswith("/replay/."):
        return
    assert "There is no Investigation at this address." in response.text
    assert response.headers["Cache-Control"] == "no-store"


async def test_an_unknown_investigation_or_tool_call_is_a_404(database: Database) -> None:
    known = await stored(database)
    async with visiting(database) as client:
        for path in (UNKNOWN, f"{UNKNOWN}/tool-calls/1", f"{known}/tool-calls/2"):
            assert (await client.get(path)).status_code == 404


async def test_a_desk_without_a_database_says_so() -> None:
    async with visiting(None) as client:
        for path in ("/replay", UNKNOWN):
            response = await client.get(path)
            assert response.status_code == 501
            assert "This Desk runs without a database" in response.text


async def test_a_database_that_is_down_is_a_friendly_503(
    empty_database: Database, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.DEBUG, scenario=SCENARIO)
    monkeypatch.setattr(logs, "_mask", str)
    # The second is there but has no tables yet.
    for database in (NO_DATABASE_HERE, empty_database):
        async with visiting(database) as client:
            for path in ("/replay", UNKNOWN, f"{UNKNOWN}/tool-calls/1"):
                response = await client.get(path)
                assert response.status_code == 503
                assert response.headers["Retry-After"] == "5"
                assert response.headers["Cache-Control"] == "no-store"
                assert "can’t be read right now" in response.text
                assert "Traceback" not in response.text
                assert "psycopg" not in response.text
            assert (await client.get("/health")).status_code == 200
    error = capfd.readouterr().err
    assert "hidden-word" not in error
    requests = [line for line in log_lines(error) if line["event"] == "request"]
    assert {line["reason"] for line in requests} == {"storage not available"}


async def test_a_slow_database_is_a_503_and_holds_up_nothing_else(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "PAGE_TIMEOUT_SECONDS", 1)
    address = await stored(database)
    store = InvestigationStore(database, SCENARIO)
    async with running_desk_with_auth(failing_disk(), store=store) as (url, issuer):
        base = url.removesuffix("/mcp")
        async with httpx2.AsyncClient(base_url=base, timeout=30) as client:
            assert (await client.get(address)).status_code == 200
            with database.connect() as blocker:
                blocker.execute("LOCK TABLE investigations")
                statuses: list[int] = []

                async def visit() -> None:
                    statuses.append((await client.get("/replay")).status_code)

                started = time.monotonic()
                async with anyio.create_task_group() as tasks:
                    for _ in range(5):
                        tasks.start_soon(visit)
                    await anyio.sleep(0.2)
                    async with Client(url, auth=BearerAuth(issuer.token())) as mcp:
                        assert (await mcp.call_tool("list_hosts", {})).is_error is False
                    # A page that was made before is still there.
                    assert (await client.get(address)).status_code == 200
                    assert statuses == []
                # All of them waited at once, not one after the other.
                assert time.monotonic() - started < 3
                blocker.rollback()
            assert statuses == [503] * 5
            assert (await client.get("/replay")).status_code == 200


# --- How much they take -------------------------------------------------------------------------


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """One entry for each time the pages connect to Postgres."""
    found: list[float] = []
    connect = Database.connect_async

    async def counted(self: Database) -> psycopg.AsyncConnection:
        found.append(time.monotonic())
        return await connect(self)

    monkeypatch.setattr(Database, "connect_async", counted)
    return found


async def test_a_page_is_read_from_postgres_once_for_many_visitors(
    database: Database, reads: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    address = await stored(database)
    reads.clear()
    async with visiting(database) as client:
        async with anyio.create_task_group() as tasks:
            for _ in range(10):
                tasks.start_soon(client.get, address)
        await client.get(address)
        response = await client.get(address, params={"utm_source": "anything"})
        assert response.headers["Cache-Control"] == "public, max-age=600"
        # Whether there is such an Investigation, and then the page.
        assert len(reads) == 2

        monkeypatch.setattr(replay_pages, "LIST_LASTS_SECONDS", 1)
        assert (await client.get("/replay")).headers["Cache-Control"] == "public, max-age=1"
        await stored(database)
        reads.clear()
        assert len(Html((await client.get("/replay")).text).links) == 4
        assert reads == []
        await anyio.sleep(1.05)
        assert len(Html((await client.get("/replay")).text).links) == 5
        assert len(reads) == 1


async def test_only_so_much_is_kept(
    database: Database, reads: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    one, two, three = [await stored(database) for _ in range(3)]
    async with visiting(database) as client:
        size = len((await client.get(one, headers={"Accept-Encoding": "gzip"})).content)
        assert size > 1000
        async with visiting(database) as other:
            kept = int((await client.head(one)).headers["Content-Length"])
            monkeypatch.setattr(replay_pages, "MOST_BYTES_KEPT", int(kept * 2.5))
            await other.get(one)
            reads.clear()
            for address in (one, two, one, three, one, two):
                await other.get(address)
    # `two` made way for `three`, because `one` was used after it.
    assert len(reads) == 3


async def test_an_old_page_is_shown_while_a_new_one_is_made(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "LIST_LASTS_SECONDS", 0.2)
    monkeypatch.setattr(replay_pages, "REFRESH_TIMEOUT_SECONDS", 0.5)
    await stored(database)
    async with visiting(database) as client:
        assert (await client.get("/replay")).status_code == 200
        await anyio.sleep(0.25)
        with database.connect() as blocker:
            blocker.execute("LOCK TABLE investigations")
            seconds: list[float] = []

            async def visit() -> None:
                started = time.monotonic()
                response = await client.get("/replay")
                assert response.status_code == 200
                assert "Scenario 5" in response.text
                seconds.append(time.monotonic() - started)

            async with anyio.create_task_group() as tasks:
                for _ in range(5):
                    tasks.start_soon(visit)
            blocker.rollback()
        # Only the first waits, and not for long.
        assert sorted(seconds)[3] < 0.3
        assert max(seconds) < 1.5
        # An old one isn't shown for ever.
        monkeypatch.setattr(replay_pages, "STALE_SECONDS", 0)
        assert (await client.get("/replay")).status_code == 200
        await anyio.sleep(0.25)
        monkeypatch.setattr(Database, "connect_async", NO_DATABASE_HERE.connect_async)
        assert (await client.get("/replay")).status_code == 503


async def test_made_up_addresses_do_not_keep_others_from_a_page(
    database: Database, reads: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "PAGE_TIMEOUT_SECONDS", 3)
    connect = Database.connect_async

    async def slowly(self: Database) -> psycopg.AsyncConnection:
        await anyio.sleep(0.1)
        return await connect(self)

    monkeypatch.setattr(Database, "connect_async", slowly)
    address = await stored(database)
    async with visiting(database) as client:
        assert (await client.get(address)).status_code == 200
        reads.clear()
        statuses: list[int] = []

        async def guess(path: str) -> None:
            statuses.append((await client.get(path)).status_code)

        started = time.monotonic()
        async with anyio.create_task_group() as tasks:
            for n in range(60):
                tasks.start_soon(guess, f"/replay/{uuid4()}")
                tasks.start_soon(guess, f"{address}/tool-calls/{n + 100}")
                tasks.start_soon(guess, f"/replay?page={n + 2}")
            await anyio.sleep(0.05)
            real = await client.get(f"{address}/tool-calls/1")
            assert real.status_code == 200
            assert time.monotonic() - started < 1
    assert statuses == [404] * 180
    # The one page, and at most one look a second at which there are.
    assert len(reads) <= 4


@pytest.mark.parametrize("which", ["made up", "real"])
async def test_a_read_is_finished_even_if_whoever_started_it_has_run_out_of_time(
    which: str, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As after an outage: everybody in line has waited a while. If the first one's limit
    # cut the read short, so would the next one's, and no page would ever come back.
    monkeypatch.setattr(replay_pages, "PAGE_TIMEOUT_SECONDS", 1)
    connect = Database.connect_async
    delays: list[float] = []

    async def late(self: Database) -> psycopg.AsyncConnection:
        await anyio.sleep(delays.pop(0) if delays else 0)
        return await connect(self)

    monkeypatch.setattr(Database, "connect_async", late)
    address = await stored(database)
    async with visiting(database) as client:
        if which == "real":
            # Learning that there is such a page takes most of the time.
            delays[:] = [0.8, 0.4]
            assert (await client.get(address)).status_code == 200
        else:
            # Waiting for the next look does.
            monkeypatch.setattr(replay_pages, "INDEX_EVERY_SECONDS", 0.8)
            assert (await client.get(UNKNOWN)).status_code == 404
            delays[:] = [0.4]
            assert (await client.get(UNKNOWN)).status_code == 404


async def test_a_database_that_hangs_gets_one_read_of_each_kind_at_a_time(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "PAGE_TIMEOUT_SECONDS", 0.4)
    monkeypatch.setattr(replay_pages, "INDEX_EVERY_SECONDS", 0)
    now, most = 0, 0

    async def hangs(_: Database) -> psycopg.AsyncConnection:
        nonlocal now, most
        now += 1
        most = max(most, now)
        try:
            await anyio.sleep_forever()
        finally:
            now -= 1
        raise AssertionError

    monkeypatch.setattr(Database, "connect_async", hangs)
    async with visiting(database) as client:
        statuses: list[int] = []

        async def visit(path: str) -> None:
            statuses.append((await client.get(path)).status_code)

        started = time.monotonic()
        async with anyio.create_task_group() as tasks:
            for _ in range(20):
                tasks.start_soon(visit, f"/replay/{uuid4()}")
                tasks.start_soon(visit, "/replay")
        # Nobody waits longer than their own limit and one read's.
        assert time.monotonic() - started < 1.5
    assert statuses == [503] * 40
    assert (now, most) == (0, 2)


async def test_the_desk_looks_which_there_are_at_most_once_a_second(
    database: Database, reads: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "INDEX_EVERY_SECONDS", 0.3)
    async with visiting(database) as client:
        for _ in range(3):
            assert (await client.get(f"/replay/{uuid4()}")).status_code == 404
    assert len(reads) == 3
    assert all(later - earlier >= 0.29 for earlier, later in pairwise(reads))


async def test_a_new_investigation_has_its_page_at_once(database: Database) -> None:
    async with visiting(database) as client:
        assert (await client.get(UNKNOWN)).status_code == 404
        for _ in range(2):
            assert (await client.get(await stored(database))).status_code == 200


async def test_too_many_different_pages_at_once_are_refused_and_the_list_is_not(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "MOST_WAITING", 2)
    addresses = [await stored(database) for _ in range(6)]
    async with visiting(database) as client:
        assert (await client.get(addresses[0])).status_code == 200
        answers: list[httpx2.Response] = []
        lists: list[int] = []

        async def visit(address: str) -> None:
            answers.append(await client.get(address))

        with database.connect() as blocker:
            blocker.execute("LOCK TABLE investigations")
            async with anyio.create_task_group() as tasks:
                for address in addresses[1:]:
                    tasks.start_soon(visit, address)
                await anyio.sleep(0.3)

                async def visit_the_list() -> None:
                    lists.append((await client.get("/replay")).status_code)

                tasks.start_soon(visit_the_list)
                await anyio.sleep(0.2)
                # They didn't wait to be refused.
                assert [answer.status_code for answer in answers] == [503] * 3
                assert "Too many visitors" in answers[0].text
                assert answers[0].headers["Retry-After"] == "5"
                blocker.rollback()
    assert sorted(answer.status_code for answer in answers) == [200, 200, 503, 503, 503]
    assert lists == [200]


async def test_pages_are_sent_compressed_to_whoever_takes_that(examples: Database) -> None:
    async with (
        visiting(examples, {"Accept-Encoding": "gzip, br"}) as modern,
        visiting(examples, {"Accept-Encoding": "identity"}) as plain,
    ):
        small, large = await modern.get("/replay"), await plain.get("/replay")
    assert small.headers["Content-Encoding"] == "gzip"
    assert "Content-Encoding" not in large.headers
    assert small.text == large.text
    assert int(small.headers["Content-Length"]) * 2 < int(large.headers["Content-Length"])


@pytest.mark.parametrize(
    ("accepts", "compressed"),
    [
        ("gzip", True),
        ("br, GZIP ; q=0.5", True),
        ("gzip;q=0", False),
        ("gzip; q=0.000, identity", False),
        ("*", True),
        ("*;q=0", False),
        ("gzip;q=nonsense", False),
        ("not-gzip", False),
        ("", False),
    ],
)
async def test_a_page_is_compressed_only_if_the_visitor_says_so(
    accepts: str, compressed: bool
) -> None:
    async with visiting(None, {"Accept-Encoding": accepts}) as client:
        response = await client.get("/replay")
    assert (response.headers.get("Content-Encoding") == "gzip") is compressed
    assert "This Desk runs without a database" in response.text


def random_text(length: int) -> str:
    """Text that hardly gets smaller when compressed."""
    return base64.b85encode(random.Random(1).randbytes(length))[:length].decode()


@asynccontextmanager
async def desk_for_slow_readers(
    database: Database, http: type[DropsSlowReaders] = DropsSlowReaders
) -> AsyncGenerator[int]:
    """A Desk on a real port, served the way `desk` does it."""
    port = free_port()
    app = create_app(failing_disk(), store=InvestigationStore(database, SCENARIO))
    async with serving(app, port, http=http):
        yield port


async def start_reading(port: int, path: str) -> socket.socket:
    """Ask for a page and take only its first bytes."""
    loop = asyncio.get_running_loop()
    reader = socket.socket()
    reader.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    reader.setblocking(False)
    await loop.sock_connect(reader, ("127.0.0.1", port))
    await loop.sock_sendall(reader, f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
    return reader


async def test_only_so_many_large_pages_are_sent_at_once(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "MOST_LARGE_AT_ONCE", 2)
    address = await stored(database, tool_calls=[a_call(result=random_text(90_000))])
    small = await stored(database)
    loop = asyncio.get_running_loop()
    async with (
        desk_for_slow_readers(database) as port,
        httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client,
    ):
        exact = f"{address}/tool-calls/1"
        readers = [await start_reading(port, exact) for _ in range(2)]
        for reader in readers:
            assert (await loop.sock_recv(reader, 15)).startswith(b"HTTP/1.1 200")
        refused = await client.get(exact)
        assert refused.status_code == 503
        assert "Too many visitors" in refused.text
        # A page of the usual size isn't affected.
        assert (await client.get(small)).status_code == 200
        for reader in readers:
            reader.close()
        with anyio.fail_after(5):
            while (await client.get(exact)).status_code != 200:
                await anyio.sleep(0.05)


async def test_a_reader_who_stops_is_dropped_with_what_was_waiting_for_them(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slow_readers, "STUCK_SECONDS", 0.5)
    lost = anyio.Event()

    class Watched(DropsSlowReaders):
        def connection_lost(self, exc: Exception | None) -> None:
            super().connection_lost(exc)
            lost.set()

    address = await stored(database, tool_calls=[a_call(result=random_text(90_000))])
    async with desk_for_slow_readers(database, Watched) as port:
        reader = await start_reading(port, f"{address}/tool-calls/1")
        # It never takes anything. Closing politely would wait for it for ever.
        with anyio.fail_after(5):
            await lost.wait()
        reader.close()


async def test_a_steady_reader_is_never_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    # The limit is for each piece. It starts again whenever one has been taken.
    monkeypatch.setattr(slow_readers, "STUCK_SECONDS", 1)
    whole = 1_000_000

    async def long_answer(scope: Scope, receive: Receive, send: Send) -> None:
        length = str(whole).encode()
        headers = [(b"content-length", length), (b"connection", b"close")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        for start in range(0, whole, 10_000):
            more = start + 10_000 < whole
            await send({"type": "http.response.body", "body": b"x" * 10_000, "more_body": more})

    port = free_port()
    loop = asyncio.get_running_loop()
    got = 0
    async with serving(long_answer, port, http=DropsSlowReaders):
        reader = await start_reading(port, "/")
        started = time.monotonic()
        with anyio.fail_after(20):
            while piece := await loop.sock_recv(reader, 10_000):
                got += piece.count(b"x")
                await anyio.sleep(len(piece) / 400_000)
        reader.close()
    assert time.monotonic() - started > 2
    assert got == whole


async def test_a_page_that_takes_too_long_in_all_is_cut_off(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "SEND_TIMEOUT_SECONDS", 0.5)
    address = await stored(database, tool_calls=[a_call(result=random_text(90_000))])
    loop = asyncio.get_running_loop()
    got = 0
    async with desk_for_slow_readers(database) as port:
        reader = await start_reading(port, f"{address}/tool-calls/1")
        # It never stops for long, so only the limit for the whole page applies.
        with anyio.fail_after(15):
            while piece := await loop.sock_recv(reader, 1000):
                got += len(piece)
                await anyio.sleep(0.03)
        reader.close()
    assert 0 < got < 90_000


async def test_a_result_far_longer_than_any_tool_gives_is_shortened_and_says_so(
    database: Database,
) -> None:
    longest_real = "x" * 80_000
    calls = [a_call(result=text) for text in (longest_real, "y" * 3_000_000)]
    calls.append(a_call(arguments={"text": "z" * 500_000}))
    address = await stored(database, tool_calls=calls)
    async with visiting(database) as client:
        real, long, asked = [
            (await client.get(f"{address}/tool-calls/{n}")).text for n in (1, 2, 3)
        ]
    assert real == f"list_hosts {{}}\n\n{longest_real}"
    assert long.count("y") == investigation_reader.MOST_SHOWN_CHARACTERS
    assert long.endswith("(Shortened. The whole result is 3,000.0 kB.)")
    assert len(asked) < 20_000
    assert "(shortened)" in asked


async def test_the_largest_investigation_there_can_be_has_a_page_of_limited_size(
    database: Database,
) -> None:
    # The worst case for size: a quote takes five characters in HTML.
    calls = [a_call(turn=n, result='"' * 60_000) for n in range(1, 60)]
    calls.append(a_call(turn=60, result="x" * 70_000, arguments={"text": "y" * 3000}))
    finding = {"evidence": ["<" * 2000] * 200, "diagnosis": "d" * 1000, "recommended_actions": []}
    address = await stored(database, tool_calls=calls, finding=finding, max_tool_calls=1000)
    async with visiting(database) as client:
        started = time.monotonic()
        page = await client.get(address)
        assert time.monotonic() - started < 5
        assert len(page.content) < 2_500_000
        shown = Html(page.text)
        # As many as fit, and a link to each of the others.
        assert len(shown.results) == investigation_reader.MOST_BYTES_IN_A_PAGE // 60_000
        assert shown.text.count("It didn’t fit on this page.") == 60 - len(shown.results)
        assert replay_view.CUT.strip() in shown.text
        assert "list_hosts(…)" in shown.text
        assert f"{address}/tool-calls/60" in shown.links
        full = (await client.get(f"{address}/tool-calls/60")).text
    assert full.endswith("\n\n" + "x" * 70_000)
    assert "y" * 3000 in full


# --- The log --------------------------------------------------------------------------------------


async def test_the_log_has_the_kind_of_page_and_not_which_one(
    examples: Database, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.configure("desk", logging.INFO, scenario=SCENARIO)
    (first, *_) = rows(examples, "investigations")
    secret = uuid4().hex
    async with visiting(examples) as client:
        await client.get("/replay", params={"token": secret})
        await client.get(f"/replay/{first['id']}")
        await client.get(f"/replay/{first['id']}/tool-calls/1")
        await client.get(f"/replay/{secret}")
        await client.get(f"/replay/a/b/{secret}")
        await client.post("/replay")
    error = capfd.readouterr().err
    requests = [line for line in log_lines(error) if line["event"] == "request"]
    assert [(line["path"], line["status"]) for line in requests] == [
        ("/replay", 200),
        ("/replay/{investigation_id}", 200),
        ("/replay/{investigation_id}/tool-calls/{position}", 200),
        ("/replay/{investigation_id}", 404),
        ("/replay/{rest:path}", 404),
        ("/replay", 405),
    ]
    assert secret not in error
    assert str(UUID(str(first["id"]))) not in error


# --- Numbers -------------------------------------------------------------------------------------


def test_numbers_are_written_for_people() -> None:
    costs = [None, Decimal(0), Decimal("0.0004"), Decimal("0.0428"), Decimal("1234.567")]
    assert [cost(usd) for usd in costs] == [
        "unknown",
        "$0",
        "under $0.001",
        "$0.043",
        "$1,234.57",
    ]
    times = [0, 0.25, 3.2, 59.96, 102.4, 3600, 10_000_000]
    assert [duration(seconds) for seconds in times] == [
        "under 0.01 s",
        "0.25 s",
        "3.2 s",
        "1 min 0 s",
        "1 min 42 s",
        "1 h 0 min",
        "2,777 h 46 min",
    ]
