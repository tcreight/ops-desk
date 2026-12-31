"""The public replay pages: what they show, what they must never show, and to whom."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from decimal import Decimal
from html.parser import HTMLParser
from typing import Any
from uuid import UUID, uuid4

import anyio
import httpx2
import psycopg
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth

from ops_desk import logs
from ops_desk.desk import investigation_reader, replay_pages, replay_view
from ops_desk.desk.app import create_app
from ops_desk.desk.database import Database
from ops_desk.desk.investigation_reader import InvestigationReader, without_the_person
from ops_desk.desk.investigation_report import InvestigationReport
from ops_desk.desk.investigation_store import InvestigationStore
from ops_desk.desk.migrate import migrate
from ops_desk.desk.replay_view import SENTENCES, cost, duration
from ops_desk.desk.scenario_labels import SCENARIO_NUMBERS, UNLISTED, public_label
from ops_desk.lab.fault_types import KNOWN_FAULT_TYPES
from ops_desk.lab.scenario import packaged_scenarios
from tests.helpers import log_lines, running_desk_with_auth
from tests.replay_demo import EXAMPLES, SCRIPTED, store_all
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
    assert "Finding written The disk sda in pve-3 is failing." in page.text
    assert "Time to diagnose Tool calls 6 Wall time" in page.text
    assert "Tokens 26,479 Cost $0.043" in page.text
    assert "No Finding It ended early: couldn't reach the model API" in page.text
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
    assert "Why: couldn't reach the model API" in failed.text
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
    monkeypatch.setattr(investigation_reader, "PAGE_SIZE", 2)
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


async def test_no_answer_says_who_reported_it(database: Database) -> None:
    who = "user_01JABCDEFGHJKMNPQRSTVWXYZ0"
    refused = (
        f"the Desk at https://their-desk.example/mcp refused this login: {who} is not on this"
        " Desk's allowlist. Ask for that id to be added. This login is kept in"
        " /home/somebody/.local/state/ops-desk."
    )
    crashed = f"the Desk at https://their-desk.example/mcp stopped working: {who} in /home/somebody"
    odd = "short"
    addresses = [
        await stored(
            database,
            by=by,
            finding=None,
            failure=f"{text} {by}",
            tool_calls=[a_call(result=f"{text} {by}", is_error=True)],
        )
        for by, text in ((who, refused), (who, crashed), (odd, "refused by"))
    ]
    async with visiting(database) as client:
        texts = [(await client.get(address)).text for address in await every_address(client)]
        assert len(texts) == 1 + 2 * len(addresses)
        for text in texts:
            for secret in (who, who[:12], odd, "somebody", "their-desk.example"):
                assert secret not in text
    report_ids = [str(row["report_id"]) for row in rows(database, "investigations")]
    assert not any(report_id in text for report_id in report_ids for text in texts)


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        ("couldn't reach the model API", "couldn't reach the model API"),
        ("host 'login-1' is not modeled", "host 'login-1' is not modeled"),
        ("write to someone@example.com", "write to (email address)"),
        (r"C:\Users\somebody\x and /Users/somebody/y", r"(home)\x and (home)/y"),
        (
            "the logins kept in /srv/somebody can't be used",
            "The Desk stopped accepting the On-call agent's login.",
        ),
    ],
)
def test_an_error_is_shown_without_the_person(error: str, shown: str) -> None:
    assert without_the_person(error) == shown


def test_a_long_error_does_not_take_long_to_clean() -> None:
    # A search that starts again at each character of a long word is slow. This compares
    # with a text that has no words, so the speed of the machine doesn't matter.
    def fastest(error: str) -> float:
        times: list[float] = []
        for _ in range(3):
            started = time.perf_counter()
            without_the_person(error)
            times.append(time.perf_counter() - started)
        return min(times)

    assert fastest("a" * 1_000_000) < 2.5 * fastest("," * 1_000_000)


async def test_errors_are_cleaned_off_the_event_loop(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: list[threading.Thread] = []

    def noting(error: str) -> str:
        threads.append(threading.current_thread())
        return without_the_person(error)

    monkeypatch.setattr(investigation_reader, "without_the_person", noting)
    calls = [a_call(result="no such host", is_error=True)]
    address = await stored(database, tool_calls=calls, finding=None, failure="it broke")
    async with visiting(database) as client:
        for path, cleaned in (("/replay", 1), (address, 2), (f"{address}/tool-calls/1", 1)):
            threads.clear()
            assert (await client.get(path)).status_code == 200
            assert len(threads) == cleaned
            assert threading.current_thread() not in threads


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
        a_call(name="get_host", arguments={"name": {"a": HOSTILE}}, result=HOSTILE, is_error=True),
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
                    r"/replay(/[0-9a-f-]{36}(/tool-calls/\d)?)?|#finding|data:image/svg\+xml,.*",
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
    assert len(connections) == len(addresses)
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
        assert len(reads) == 1

        monkeypatch.setattr(replay_pages, "LIST_LASTS_SECONDS", 1)
        assert (await client.get("/replay")).headers["Cache-Control"] == "public, max-age=1"
        await stored(database)
        reads.clear()
        assert len(Html((await client.get("/replay")).text).links) == 3
        assert reads == []
        await anyio.sleep(1.05)
        assert len(Html((await client.get("/replay")).text).links) == 4
        assert len(reads) == 1


async def test_only_so_much_is_kept(
    database: Database, reads: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_pages, "MOST_PAGES_KEPT", 2)
    one, two, three = [await stored(database) for _ in range(3)]
    reads.clear()
    async with visiting(database) as client:
        for address in (one, two, one, three, one, two):
            await client.get(address)
        # `two` made way for `three`, because `one` was used after it.
        assert len(reads) == 4
        monkeypatch.setattr(replay_pages, "LARGEST_PAGE_KEPT", 10)
        for _ in range(2):
            await client.get(three)
        assert len(reads) == 6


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


async def test_a_visitor_who_takes_nothing_compressed_gets_a_page_in_pieces(
    database: Database,
) -> None:
    # A report this uniform is tiny compressed, so asking for it costs a visitor nothing.
    # Whole copies for a few slow visitors would fill the machine's memory.
    result = "x" * 3_000_000
    address = await stored(database, tool_calls=[a_call(result=result)])
    app = create_app(failing_disk(), store=InvestigationStore(database, SCENARIO))
    for method, expected in (("GET", f"list_hosts {{}}\n\n{result}".encode()), ("HEAD", b"")):
        sent: list[Any] = []

        async def receive() -> dict[str, Any]:
            await anyio.sleep_forever()
            raise AssertionError

        async def send(message: Any, sent: list[Any] = sent) -> None:
            sent.append(message)

        path = f"{address}/tool-calls/1"
        scope: dict[str, Any] = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}
        scope |= {"http_version": "1.1", "method": method, "scheme": "http", "path": path}
        scope |= {"raw_path": path.encode(), "query_string": b"", "root_path": ""}
        scope |= {"headers": [(b"host", b"desk.example")], "client": None, "server": None}
        await app(scope, receive, send)
        assert dict(sent[0]["headers"])[b"content-length"] == str(len(result) + 15).encode()
        pieces = [message.get("body", b"") for message in sent[1:]]
        assert b"".join(pieces) == expected
        assert max(map(len, pieces)) <= replay_pages.PIECE_BYTES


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
        assert len(page.content) < 5_000_000
        shown = Html(page.text)
        # As many as fit, and a link to each of the others.
        assert len(shown.results) == investigation_reader.MOST_RESULT_BYTES // 60_000
        assert shown.text.count("It is too long for this page.") == 60 - len(shown.results)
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
