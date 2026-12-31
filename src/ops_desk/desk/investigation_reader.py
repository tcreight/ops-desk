"""Read stored Investigations for the public pages, and nothing that isn't public.

What leaves this module may be shown to anybody. It never has the Scenario's name,
which can give the Fault away, or anything that identifies whoever reported the
Investigation. The rest is still untrusted: a client wrote it.

Postgres itself refuses a write here, because every read is in a read-only
transaction. As with storing, there is a connection for each read and no pool.

Errors are cleaned in a thread. One can be megabytes long, and tool calls go on meanwhile.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import psycopg
from anyio import to_thread
from psycopg.rows import DictRow, dict_row

from ops_desk.desk.database import Database
from ops_desk.desk.scenario_labels import public_label

PAGE_SIZE = 20
# The most of one Investigation that is read at once. A result that is left out has a
# page of its own. The longest answer of any tool is about 60 kB, and a real
# Investigation has a few of those at most.
LONGEST_RESULT_BYTES = 64 * 1024
MOST_RESULT_BYTES = 512 * 1024
LONGEST_ARGUMENTS_BYTES = 2000
# So a query that has lost its caller doesn't go on in the database.
STATEMENT_TIMEOUT_MS = 8000
# The list shows only the start of these.
_PREVIEW_CHARACTERS = 2000


@dataclass(frozen=True)
class InvestigationSummary:
    id: UUID
    stored_at: datetime
    # Never its name.
    scenario_label: str
    incident_id: str
    incident_summary: str
    model: str
    # One of these is None.
    diagnosis: str | None
    failure: str | None
    # Time to diagnose.
    tool_calls: int
    input_tokens: int
    output_tokens: int
    # None means unknown.
    cost_usd: Decimal | None
    wall_seconds: float


@dataclass(frozen=True)
class StoredToolCall:
    position: int
    turn: int
    name: str
    # None: too long to read along with the rest. See `tool_call_text`.
    arguments: dict[str, Any] | None
    result: str | None
    result_bytes: int
    is_error: bool
    seconds: float


@dataclass(frozen=True)
class StoredInvestigation(InvestigationSummary):
    fired_at: datetime
    subject: str | None
    max_tool_calls: int
    evidence: list[str]
    recommended_actions: list[str]
    calls: list[StoredToolCall]
    # By turn.
    remarks: dict[int, str]


@dataclass(frozen=True)
class InvestigationReader:
    database: Database

    @asynccontextmanager
    async def reading(self) -> AsyncGenerator[psycopg.AsyncCursor[DictRow]]:
        """A cursor in one transaction, in which Postgres refuses every write."""
        async with await self.database.connect_async() as connection:
            await connection.set_read_only(True)
            async with connection.cursor(row_factory=dict_row) as cursor:
                # Until the transaction ends, so this works behind a pooler too.
                await cursor.execute(
                    "SELECT set_config('statement_timeout', %s, true)", [str(STATEMENT_TIMEOUT_MS)]
                )
                yield cursor

    async def newest(self, page: int) -> tuple[list[InvestigationSummary], bool]:
        """One page of Investigations, from 1, and whether there are more after it."""
        async with self.reading() as cursor:
            await cursor.execute(
                f"""
                SELECT {_SUMMARY_COLUMNS},
                    left(incident_summary, %(preview)s) AS incident_summary,
                    left(diagnosis, %(preview)s) AS diagnosis,
                    left({_FAILURE}, %(preview)s) AS failure
                FROM investigations AS i
                ORDER BY reported_at DESC, id
                LIMIT %(rows)s OFFSET %(skip)s
                """,
                {
                    "preview": _PREVIEW_CHARACTERS,
                    "rows": PAGE_SIZE + 1,
                    "skip": PAGE_SIZE * (page - 1),
                },
            )
            rows = await cursor.fetchall()
        shown = await to_thread.run_sync(
            lambda: [InvestigationSummary(**_summary(row)) for row in rows[:PAGE_SIZE]]
        )
        return shown, len(rows) > PAGE_SIZE

    async def investigation(self, wanted: UUID) -> StoredInvestigation | None:
        async with self.reading() as cursor:
            await cursor.execute(
                f"""
                SELECT {_SUMMARY_COLUMNS}, incident_summary, diagnosis, {_FAILURE} AS failure,
                    incident_fired_at AS fired_at, incident_subject AS subject, max_tool_calls,
                    coalesce(evidence, '{{}}') AS evidence,
                    coalesce(recommended_actions, '{{}}') AS recommended_actions
                FROM investigations AS i
                WHERE id = %s
                """,
                [wanted],
            )
            if (row := await cursor.fetchone()) is None:
                return None
            # Postgres adds up the sizes, so what is over the limit is never sent.
            await cursor.execute(
                f"""
                WITH sized AS (
                    SELECT *, octet_length(result) AS result_bytes,
                        sum(octet_length(result))
                            FILTER (WHERE octet_length(result) <= %(longest)s)
                            OVER (ORDER BY position) AS so_far
                    FROM tool_calls
                    WHERE investigation_id = %(wanted)s
                )
                SELECT position, turn, name, is_error, c.seconds, result_bytes,
                    CASE WHEN octet_length(arguments::text) <= %(longest_arguments)s
                        THEN arguments END AS arguments,
                    CASE WHEN result_bytes <= %(longest)s AND so_far <= %(most)s
                        THEN {_RESULT} END AS result
                FROM sized AS c JOIN investigations AS i ON i.id = c.investigation_id
                ORDER BY position
                """,
                {
                    "wanted": wanted,
                    "longest": LONGEST_RESULT_BYTES,
                    "most": MOST_RESULT_BYTES,
                    "longest_arguments": LONGEST_ARGUMENTS_BYTES,
                },
            )
            calls = await cursor.fetchall()
            await cursor.execute(
                "SELECT turn, text FROM remarks WHERE investigation_id = %s ORDER BY turn",
                [wanted],
            )
            remarks = {remark["turn"]: remark["text"] for remark in await cursor.fetchall()}
        return await to_thread.run_sync(
            lambda: StoredInvestigation(
                **_summary(row),
                calls=[StoredToolCall(**_public_call(call)) for call in calls],
                remarks=remarks,
            )
        )

    async def tool_call_text(self, wanted: UUID, position: int) -> str | None:
        """One tool call in full: its name and arguments, an empty line, and its result."""
        async with self.reading() as cursor:
            await cursor.execute(
                f"""
                SELECT name, arguments::text AS arguments, is_error, {_RESULT} AS result
                FROM tool_calls AS c JOIN investigations AS i ON i.id = c.investigation_id
                WHERE investigation_id = %s AND position = %s
                """,
                [wanted, position],
            )
            if (row := await cursor.fetchone()) is None:
                return None
        call = await to_thread.run_sync(_public_call, row)
        return f"{call['name']} {call['arguments']}\n\n{call['result']}"


# The number of tool calls is counted, because the reported one is checked against it.
_SUMMARY_COLUMNS = """
    i.id, reported_at AS stored_at, scenario, incident_id, model, cost_usd, wall_seconds,
    uncached_input_tokens + cache_write_tokens + cache_read_tokens AS input_tokens, output_tokens,
    (SELECT count(*) FROM tool_calls WHERE investigation_id = i.id) AS tool_calls
"""
# The two texts that can quote the Desk refusing the person who ran the agent. Postgres
# takes out who that is, so it never even gets here.
_FAILURE = "replace(failure, reported_by, '(user)')"
_RESULT = "CASE WHEN is_error THEN replace(result, reported_by, '(user)') ELSE result END"


def _summary(row: DictRow) -> dict[str, Any]:
    scenario = row.pop("scenario")
    failure = row["failure"]
    return {
        **row,
        "scenario_label": public_label(scenario),
        "failure": None if failure is None else without_the_person(failure),
    }


def _public_call(row: DictRow) -> dict[str, Any]:
    if row["is_error"] and row["result"] is not None:
        return {**row, "result": without_the_person(row["result"])}
    return row


# --- Who ran the agent ------------------------------------------------------------------

# The agent writes its errors for the person at the terminal. Those about their login can
# name their account and the directory it is kept in, so none of that text is shown.
_ABOUT_A_LOGIN = re.compile(r"\b(?:the login to the Desk|refused this login|the logins kept in)\b")
_IDENTIFYING = (
    # Where their Desk is. On this page, that is no news.
    (re.compile(r"\bthe Desk at https?://\S+"), "the Desk"),
    # A home directory has their name in it.
    (re.compile(r"(?:/home|/Users|[A-Za-z]:\\Users)[/\\][^\s/\\]+"), "(home)"),
    # WorkOS ids, and email addresses. An address is only looked for where a word starts and
    # `++` never gives back what it took, or a long word would be searched again and again.
    (re.compile(r"\b(?:user|org|client|session)_[A-Za-z0-9]{8,}"), "(id)"),
    (re.compile(r"(?<![\w.+-])[\w.+-]++@[\w-]{1,63}\.[\w.-]{1,190}"), "(email address)"),
)


def without_the_person(error: str) -> str:
    """An error as the agent recorded it, without who ran the agent and where."""
    if _ABOUT_A_LOGIN.search(error):
        return "The Desk stopped accepting the On-call agent's login."
    for pattern, instead in _IDENTIFYING:
        error = pattern.sub(instead, error)
    return error
