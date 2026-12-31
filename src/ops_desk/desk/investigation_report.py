"""What the On-call agent sends to `POST /investigations`, checked strictly.

This is the Desk's half of a contract between two packages that can't import
each other (ADR-0004). The agent's half is `ops_desk.oncall.desk_report`. Any
change that an agent already in use would trip over needs a new version.

A client wrote all of it. Being on the allowlist proves who sent a report, not
that what it says is true, so nothing here is more than that person's account.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

REPORT_VERSION = 1

# The most a report may take. The largest answer any tool gives is about 60 kB,
# and the agent makes at most 30 calls by default. The README says what happens
# to a larger report.
MAX_REPORT_BYTES = 4 * 1024 * 1024
# A real report is nearly all long strings. Many tiny values cost far more memory
# to read than they take up in the body: 4 MB of them would need most of the
# 256 MB machine.
MAX_REPORT_VALUES = 50_000
# The agent's own limit is the same (`oncall/config.py`); a test compares them.
MAX_TOOL_CALLS = 1000
MAX_ITEMS = 200


# The closing quote is optional so that this matches at every opening one. If it
# could fail, a body full of quotes would be read again from each of them.
_JSON_STRING = re.compile(rb'"(?:[^"\\]++|\\.)*+"?', re.DOTALL)


def has_too_many_values(body: bytes) -> bool:
    """Whether the JSON in `body` is too costly to read. Doesn't parse it."""
    outside_strings = _JSON_STRING.sub(b"", body)
    return sum(outside_strings.count(mark) for mark in (b",", b"[", b"{")) > MAX_REPORT_VALUES


def _storable(text: str) -> str:
    if "\x00" in text:
        raise ValueError("must not contain a NUL character, which Postgres can't store")
    return text


def _storable_json(value: dict[str, Any]) -> dict[str, Any]:
    pending: list[Any] = [value]
    while pending:
        match pending.pop():
            case dict() as fields:  # pyright: ignore[reportUnknownVariableType]
                pending += [*fields.keys(), *fields.values()]  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            case list() as items:  # pyright: ignore[reportUnknownVariableType]
                pending += items
            case str() as text:
                _storable(text)
            case float() as number if not math.isfinite(number):
                raise ValueError("must not contain a number that is out of range")
            case _:
                pass
    # Numbers can be too long for Python to write back.
    json.dumps(value)
    return value


def _storable_time(at: datetime) -> datetime:
    try:
        # Postgres would take these, but Python couldn't read them back.
        at.astimezone(UTC)
    except OverflowError:
        raise ValueError("must be a time that exists in UTC, in the years 1 to 9999") from None
    return at


_Text = Annotated[str, AfterValidator(_storable)]
_Name = Annotated[_Text, Field(min_length=1, max_length=200)]
_Seconds = Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)]
_Count = Annotated[int, Field(ge=0, le=10**12)]
# Each turn but the last makes at least one call.
_Turn = Annotated[int, Field(ge=0, le=MAX_TOOL_CALLS + 1)]


class _Reported(BaseModel):
    # Strict and nothing extra: a field that is dropped or converted without a
    # word would make the stored record differ from the one the agent printed.
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ReportedIncident(_Reported):
    id: _Name
    summary: _Text
    fired_at: Annotated[AwareDatetime, AfterValidator(_storable_time)]
    subject: _Text | None


class ReportedToolCall(_Reported):
    turn: _Turn
    name: _Name
    arguments: Annotated[dict[str, JsonValue], AfterValidator(_storable_json)]
    result: _Text
    is_error: bool
    seconds: _Seconds


class ReportedRemark(_Reported):
    turn: _Turn
    text: Annotated[_Text, Field(min_length=1)]


class ReportedFinding(_Reported):
    evidence: Annotated[list[_Text], Field(max_length=MAX_ITEMS)]
    diagnosis: Annotated[_Text, Field(min_length=1)]
    recommended_actions: Annotated[list[_Text], Field(max_length=MAX_ITEMS)]


class ReportedTokens(_Reported):
    uncached_input: _Count
    cache_write: _Count
    cache_read: _Count
    output: _Count


class ReportedTime(_Reported):
    tool_calls: _Count
    tokens: ReportedTokens
    # Null means unknown, so the field can't be left out.
    cost_usd: Annotated[
        Decimal | None, Field(ge=0, le=1_000_000, max_digits=30, allow_inf_nan=False)
    ]
    wall_seconds: _Seconds


class InvestigationReport(_Reported):
    version: Literal[1]
    # The same for every attempt to send one Investigation.
    report_id: UUID
    incident: ReportedIncident
    model: _Name
    max_tool_calls: Annotated[int, Field(ge=1, le=1_000_000)]
    tool_calls: Annotated[list[ReportedToolCall], Field(max_length=MAX_TOOL_CALLS)]
    remarks: Annotated[list[ReportedRemark], Field(max_length=MAX_TOOL_CALLS + 1)]
    finding: ReportedFinding | None
    failure: Annotated[_Text, Field(min_length=1)] | None
    time_to_diagnose: ReportedTime

    @model_validator(mode="after")
    def _adds_up(self) -> Self:
        if (self.finding is None) == (self.failure is None):
            raise ValueError("an Investigation ends in either a Finding or a failure")
        if self.time_to_diagnose.tool_calls != len(self.tool_calls):
            raise ValueError("time_to_diagnose.tool_calls is not the number of tool_calls")
        for name, turns in (
            ("tool_calls", [call.turn for call in self.tool_calls]),
            ("remarks", [remark.turn for remark in self.remarks]),
        ):
            if turns != sorted(turns):
                raise ValueError(f"{name} are not in the order of their turns")
        if len({remark.turn for remark in self.remarks}) != len(self.remarks):
            raise ValueError("a turn has more than one remark")
        return self
