"""Store Investigations in Postgres.

It connects for each report and keeps no pool. The Desk stores one Investigation
every few minutes at most, and both it and Neon scale to zero, so a pooled
connection would usually be dead by the time it was wanted.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import anyio
import psycopg
from psycopg.types.json import Jsonb

from ops_desk.desk.database import Database
from ops_desk.desk.investigation_report import InvestigationReport

# Connecting and writing together. The agent waits longer than this.
STORE_TIMEOUT_SECONDS = 20


class ReportConflictError(Exception):
    """This person already sent a different report with the same id."""


@dataclass(frozen=True)
class Stored:
    id: UUID
    # False if an earlier attempt had already stored it.
    is_new: bool


@dataclass(frozen=True)
class InvestigationStore:
    database: Database
    # What the Desk is serving. The agent doesn't know it, because the name can
    # give the Fault away, so the Desk adds it here and never sends it back.
    scenario: str

    async def save(self, report: InvestigationReport, *, reported_by: str, sha256: bytes) -> Stored:
        """Store the whole report or none of it. Storing it again changes nothing.

        Raises `ReportConflictError`, `psycopg.Error` or `TimeoutError`.
        """
        with anyio.fail_after(STORE_TIMEOUT_SECONDS):
            async with await self.database.connect_async() as connection:
                return await _save(connection, report, reported_by, sha256, self.scenario)


async def _save(
    connection: psycopg.AsyncConnection,
    report: InvestigationReport,
    reported_by: str,
    sha256: bytes,
    scenario: str,
) -> Stored:
    spent = report.time_to_diagnose
    finding = report.finding
    row = {
        "reported_by": reported_by,
        "report_id": report.report_id,
        "report_sha256": sha256,
        "scenario": scenario,
        "incident_id": report.incident.id,
        "incident_summary": report.incident.summary,
        "incident_fired_at": report.incident.fired_at,
        "incident_subject": report.incident.subject,
        "model": report.model,
        "max_tool_calls": report.max_tool_calls,
        "uncached_input_tokens": spent.tokens.uncached_input,
        "cache_write_tokens": spent.tokens.cache_write,
        "cache_read_tokens": spent.tokens.cache_read,
        "output_tokens": spent.tokens.output,
        "cost_usd": spent.cost_usd,
        "wall_seconds": spent.wall_seconds,
        "diagnosis": finding.diagnosis if finding else None,
        "evidence": finding.evidence if finding else None,
        "recommended_actions": finding.recommended_actions if finding else None,
        "failure": report.failure,
    }
    # Waits for another attempt at the same report, so only one can insert it.
    inserted = await connection.execute(
        """
        INSERT INTO investigations (
            reported_by, report_id, report_sha256, scenario,
            incident_id, incident_summary, incident_fired_at, incident_subject,
            model, max_tool_calls,
            uncached_input_tokens, cache_write_tokens, cache_read_tokens, output_tokens,
            cost_usd, wall_seconds,
            diagnosis, evidence, recommended_actions, failure
        ) VALUES (
            %(reported_by)s, %(report_id)s, %(report_sha256)s, %(scenario)s,
            %(incident_id)s, %(incident_summary)s, %(incident_fired_at)s, %(incident_subject)s,
            %(model)s, %(max_tool_calls)s,
            %(uncached_input_tokens)s, %(cache_write_tokens)s, %(cache_read_tokens)s,
            %(output_tokens)s, %(cost_usd)s, %(wall_seconds)s,
            %(diagnosis)s, %(evidence)s, %(recommended_actions)s, %(failure)s
        )
        ON CONFLICT (reported_by, report_id) DO NOTHING
        RETURNING id
        """,
        row,
    )
    if (new := await inserted.fetchone()) is None:
        found = await connection.execute(
            "SELECT id, report_sha256 FROM investigations"
            " WHERE reported_by = %(reported_by)s AND report_id = %(report_id)s",
            row,
        )
        earlier = await found.fetchone()
        if earlier is None or earlier[1] != sha256:
            raise ReportConflictError
        return Stored(earlier[0], is_new=False)
    async with connection.cursor() as cursor:
        await cursor.executemany(
            "INSERT INTO tool_calls"
            " (investigation_id, position, turn, name, arguments, result, is_error, seconds)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    new[0],
                    n,
                    call.turn,
                    call.name,
                    Jsonb(call.arguments),
                    call.result,
                    call.is_error,
                    call.seconds,
                )
                for n, call in enumerate(report.tool_calls, start=1)
            ],
        )
        await cursor.executemany(
            "INSERT INTO remarks (investigation_id, turn, text) VALUES (%s, %s, %s)",
            [(new[0], remark.turn, remark.text) for remark in report.remarks],
        )
    return Stored(new[0], is_new=True)
