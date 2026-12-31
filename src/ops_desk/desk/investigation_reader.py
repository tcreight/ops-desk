"""Read stored Investigations for the public pages, and nothing that isn't public.

What leaves this module may be shown to anybody. It never has the Scenario's name,
which can give the Fault away, or anything that identifies whoever reported the
Investigation. The rest is still untrusted: a client wrote it.

Postgres itself refuses a write here, because every read is in a read-only
transaction. As with storing, there is a connection for each read and no pool.

The agent writes its errors for whoever runs it, and they can name that person in ways
nobody can list. So those are never shown: each kind has a sentence of its own here.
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
from psycopg.rows import DictRow, dict_row

from ops_desk.desk.database import Database
from ops_desk.desk.scenario_labels import public_label

PAGE_SIZE = 20
# The newest this many have pages.
MOST_LISTED = 10_000
# The most of one Investigation that is on its page: arguments and results together. A
# result that doesn't fit has a page of its own.
LONGEST_RESULT_BYTES = 64 * 1024
LONGEST_ARGUMENTS_BYTES = 2000
MOST_BYTES_IN_A_PAGE = 256 * 1024
# And there, only the start of it. The longest answer of any tool is about 80 kB.
MOST_SHOWN_CHARACTERS = 100_000
MOST_ARGUMENTS_CHARACTERS = 10_000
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
    # The result is an error of the agent's own, so `result` is our sentence for it.
    is_reworded: bool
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

    async def index(self) -> dict[UUID, int]:
        """The Investigations that have a page, and the number of tool calls in each."""
        async with self.reading() as cursor:
            await cursor.execute(
                """
                SELECT id, (SELECT count(*) FROM tool_calls WHERE investigation_id = i.id) AS calls
                FROM investigations AS i ORDER BY reported_at DESC, id LIMIT %s
                """,
                [MOST_LISTED],
            )
            return {row["id"]: row["calls"] for row in await cursor.fetchall()}

    async def newest(self, page: int) -> tuple[list[InvestigationSummary], bool]:
        """One page of Investigations, from 1, and whether there are more after it."""
        async with self.reading() as cursor:
            await cursor.execute(
                f"""
                SELECT {_SUMMARY_COLUMNS},
                    left(incident_summary, %(preview)s) AS incident_summary,
                    left(diagnosis, %(preview)s) AS diagnosis,
                    left(failure, %(preview)s) AS failure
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
        return [InvestigationSummary(**_summary(row)) for row in rows[:PAGE_SIZE]], (
            len(rows) > PAGE_SIZE
        )

    async def investigation(self, wanted: UUID) -> StoredInvestigation | None:
        async with self.reading() as cursor:
            await cursor.execute(
                f"""
                SELECT {_SUMMARY_COLUMNS}, incident_summary, diagnosis,
                    left(failure, %(preview)s) AS failure,
                    incident_fired_at AS fired_at, incident_subject AS subject, max_tool_calls,
                    coalesce(evidence, '{{}}') AS evidence,
                    coalesce(recommended_actions, '{{}}') AS recommended_actions
                FROM investigations AS i
                WHERE id = %(wanted)s
                """,
                {"wanted": wanted, "preview": _PREVIEW_CHARACTERS},
            )
            if (row := await cursor.fetchone()) is None:
                return None
            # Postgres adds up the sizes, so what is over the limit is never sent.
            await cursor.execute(
                """
                WITH sized AS (
                    SELECT *, octet_length(result) AS result_bytes,
                        octet_length(result) <= %(longest)s AS result_fits,
                        octet_length(arguments::text) <= %(longest_arguments)s AS arguments_fit
                    FROM tool_calls
                    WHERE investigation_id = %(wanted)s
                ), summed AS (
                    SELECT *, sum(
                        CASE WHEN result_fits THEN result_bytes ELSE 0 END
                        + CASE WHEN arguments_fit THEN octet_length(arguments::text) ELSE 0 END
                    ) OVER (ORDER BY position) <= %(most)s AS there_is_room
                    FROM sized
                )
                SELECT position, turn, name, is_error, seconds, result_bytes,
                    CASE WHEN arguments_fit AND there_is_room THEN arguments END AS arguments,
                    CASE WHEN result_fits AND there_is_room THEN result END AS result,
                    CASE WHEN is_error THEN left(result, 500) END AS error_start
                FROM summed
                ORDER BY position
                """,
                {
                    "wanted": wanted,
                    "longest": LONGEST_RESULT_BYTES,
                    "most": MOST_BYTES_IN_A_PAGE,
                    "longest_arguments": LONGEST_ARGUMENTS_BYTES,
                },
            )
            calls = [_tool_call(call) for call in await cursor.fetchall()]
            await cursor.execute(
                "SELECT turn, text FROM remarks WHERE investigation_id = %s ORDER BY turn",
                [wanted],
            )
            remarks = {remark["turn"]: remark["text"] for remark in await cursor.fetchall()}
        return StoredInvestigation(**_summary(row), calls=calls, remarks=remarks)

    async def tool_call_text(self, wanted: UUID, position: int) -> str | None:
        """One tool call by itself: its name and arguments, an empty line, and its result."""
        async with self.reading() as cursor:
            await cursor.execute(
                """
                SELECT name, is_error, octet_length(result) AS result_bytes,
                    left(arguments::text, %(arguments)s) AS arguments,
                    length(arguments::text) > %(arguments)s AS arguments_cut,
                    left(result, %(result)s) AS result, length(result) > %(result)s AS result_cut
                FROM tool_calls
                WHERE investigation_id = %(wanted)s AND position = %(position)s
                """,
                {
                    "wanted": wanted,
                    "position": position,
                    "arguments": MOST_ARGUMENTS_CHARACTERS,
                    "result": MOST_SHOWN_CHARACTERS,
                },
            )
            if (row := await cursor.fetchone()) is None:
                return None
        result, is_reworded = _public_result(row["name"], row["result"], row["is_error"])
        asked = (
            f"{row['name']} {row['arguments']}{' … (shortened)' if row['arguments_cut'] else ''}"
        )
        if row["result_cut"] and not is_reworded:
            whole = f"{row['result_bytes'] / 1000:,.1f} kB"
            result += f"\n\n(Shortened. The whole result is {whole}.)"
        return f"{asked}\n\n{result}"


# The number of tool calls is counted, because the reported one is checked against it.
_SUMMARY_COLUMNS = """
    i.id, reported_at AS stored_at, scenario, incident_id, model, cost_usd, wall_seconds,
    uncached_input_tokens + cache_write_tokens + cache_read_tokens AS input_tokens, output_tokens,
    (SELECT count(*) FROM tool_calls WHERE investigation_id = i.id) AS tool_calls
"""


def _summary(row: DictRow) -> dict[str, Any]:
    scenario = row.pop("scenario")
    failure = row["failure"]
    return {
        **row,
        "scenario_label": public_label(scenario),
        "failure": None if failure is None else public_failure(failure),
    }


def _tool_call(row: DictRow) -> StoredToolCall:
    # Whose error it is shows at the start, even if the whole doesn't fit on the page.
    shown, is_reworded = _public_result(row["name"], row.pop("error_start") or "", row["is_error"])
    if is_reworded:
        row["result"] = shown
    return StoredToolCall(**row, is_reworded=is_reworded)


# --- Errors -----------------------------------------------------------------------------

OTHER_FAILURE = "The agent stopped because of an error."
OTHER_ERROR = "The agent recorded an error of its own, which isn’t shown here."

# How the agent's reasons start (`ops_desk.oncall`), and what the pages say instead. In
# this order: the first that fits. A test compares them with what the agent writes.
_FAILURES = tuple(
    (re.compile(start), shown)
    for start, shown in (
        (r"couldn't reach the model API", "The agent couldn't reach the model API."),
        (r"Anthropic's rate limit", "The model API's rate limit stopped the agent."),
        (r"Anthropic (rejected|has no)", "The model API didn't accept the agent's settings."),
        (
            r"the model API sent a response",
            "The model API sent an answer that the agent couldn't read.",
        ),
        (r"the model API", "The model API failed or refused the agent's request."),
        (r"the model refused", "The model refused to continue."),
        (r"the model's turn was cut off", "The model's answer was too long and was cut off."),
        (r"the Investigation outgrew", "The Investigation became too long for the model."),
        (r"the model kept asking", "The model kept asking for tools after its last tool call."),
        (r"the model ended without", "The model ended without writing a valid Finding."),
        (r"the model stopped early", "The model stopped early."),
        (r"interrupted", "Somebody stopped the agent before it finished."),
        (r"the login to the Desk", "The agent's login to the Desk stopped working."),
        (r"the Desk at \S+ refused", "The Desk refused the agent's login."),
        (r"the Desk at \S+ stopped", "The Desk stopped answering."),
    )
)
# The model asked for something that isn't there. The first two are the Desk's own answers,
# which know nothing about who asked, and the third is a list of its tools. A test
# compares them with what a Desk gives.
_SHOWN_AS_IT_IS = (
    "Error executing tool {name}: ",
    "{name} has no argument '",
    "There is no tool '{name}'",
)


def public_failure(failure: str) -> str:
    return next((shown for start, shown in _FAILURES if start.match(failure)), OTHER_FAILURE)


def _public_result(tool: str, result: str, is_error: bool) -> tuple[str, bool]:
    """What to show of a tool call's result, and whether that is something else."""
    if not is_error or result.startswith(tuple(s.format(name=tool) for s in _SHOWN_AS_IT_IS)):
        return result, False
    # A call that ended the Investigation has the same text as the failure.
    known = public_failure(result)
    return (OTHER_ERROR if known == OTHER_FAILURE else known), True
