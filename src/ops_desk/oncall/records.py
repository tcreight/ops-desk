"""The record of one Investigation, in the glossary's terms (GLOSSARY.md)."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Annotated, Any, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

# Terminal escape sequences: titles and links (OSC), then colours and cursor moves (CSI).
_ESCAPES = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
)
# Every other control character but tab and newline.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """What the model wrote, without what a terminal would act on.

    That includes NUL, which Postgres can't store: one in a report makes the Desk
    refuse all of it.
    """
    return _CONTROLS.sub("", _ESCAPES.sub("", text)).strip()


def _not_blank(text: str) -> str:
    if not (text := printable(text)):
        raise ValueError("must not be blank")
    return text


# A validator, not `min_length`, which would let a string of spaces through. The
# model API doesn't enforce length limits either, so this is the only check.
_Text = Annotated[str, AfterValidator(_not_blank)]


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class Incident(_Record):
    """The Incident as the Desk describes it.

    The agent's own copy of the shape, because it can't import the Lab's
    (ADR-0004). Fields the Desk may add later are ignored.
    """

    id: str
    summary: str
    fired_at: AwareDatetime
    subject: str | None = None


class Finding(_Record):
    """The On-call agent's written diagnosis of an Incident."""

    # `forbid` puts `additionalProperties: false` in the schema, which
    # structured outputs require.
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Evidence comes first so the model sets out what it saw before it concludes.
    evidence: list[_Text] = Field(
        description="What you observed that supports the diagnosis or rules out another one. "
        "One observation per item, with the names, values and times the tools returned."
    )
    diagnosis: _Text = Field(
        description="The most likely explanation of the Incident and how sure you are. "
        "Say so plainly if nothing is wrong, or if the evidence doesn't settle it."
    )
    recommended_actions: list[_Text] = Field(
        description="Steps for a human to take, most important first. Empty if no action is needed."
    )


class ToolCall(_Record):
    """One call to a Desk tool."""

    # Which of the model's turns asked for it, from 1. The agent makes the first
    # call itself, before any turn, so that one has 0.
    turn: int
    name: str
    arguments: dict[str, Any]
    # The exact text the model was given.
    result: str
    is_error: bool
    seconds: float


class Remark(_Record):
    """What the model wrote in one turn, beside its tool calls or before the Finding.

    The nearest there is to its reasoning. Its thinking isn't kept: the agent never
    asks for it in readable form. Many turns have no remark. If the last turn should
    have been a Finding and wasn't, what it said instead is a remark too.
    """

    # The tool calls it goes with have the same number.
    turn: int
    text: _Text


class TokenUsage(_Record):
    """Tokens by the rate they are billed at. The three input kinds don't overlap."""

    uncached_input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    @property
    def total_input(self) -> int:
        return self.uncached_input + self.cache_write + self.cache_read

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            uncached_input=self.uncached_input + other.uncached_input,
            cache_write=self.cache_write + other.cache_write,
            cache_read=self.cache_read + other.cache_read,
            output=self.output + other.output,
        )


class TimeToDiagnose(_Record):
    tool_calls: int
    tokens: TokenUsage
    # None when the model has no known price. Never a guess.
    cost_usd: Decimal | None
    wall_seconds: float


class Investigation(_Record):
    """One run of the On-call agent on one Incident.

    Its first tool call is the one that read the Incident. It ends in a Finding
    or in a failure, never both. A failed Investigation is
    still a record, because its tool calls and tokens were spent all the same.
    """

    incident: Incident
    model: str
    max_tool_calls: int
    tool_calls: tuple[ToolCall, ...]
    remarks: tuple[Remark, ...] = ()
    finding: Finding | None = None
    failure: str | None = None
    time_to_diagnose: TimeToDiagnose

    @property
    def used_every_tool_call(self) -> bool:
        return len(self.tool_calls) >= self.max_tool_calls

    @model_validator(mode="after")
    def _ends_one_way(self) -> Self:
        if (self.finding is None) == (self.failure is None):
            raise ValueError("an Investigation ends in either a Finding or a failure")
        return self
