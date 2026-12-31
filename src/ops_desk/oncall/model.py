"""What the agent loop needs from a model. Tests script it; Claude implements it.

A conversation keeps its own history. The loop never sees provider messages, so
it can't edit an earlier one, which matters: Claude's thinking blocks are only
valid while everything before them is unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ops_desk.oncall.records import TokenUsage


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolRequest:
    """The model asking for one tool call."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolReply:
    request_id: str
    text: str
    is_error: bool


@dataclass(frozen=True)
class ModelTurn:
    # The last text in the turn, which is the Finding if it ends the conversation.
    text: str
    usage: TokenUsage
    tool_requests: Sequence[ToolRequest] = field(default_factory=tuple[ToolRequest, ...])
    # What else the model wrote for its reader: beside its tool calls, or before the
    # Finding. Never its thinking.
    remark: str = ""
    # Why the model stopped before finishing its turn, or None if it finished.
    # Nothing in a cut-short turn can be trusted to be complete.
    cut_short: str | None = None
    # False when the provider reports the turn's tokens but doesn't charge for them.
    billed: bool = True


class ModelConversation(Protocol):
    async def send(
        self,
        *,
        tool_replies: Sequence[ToolReply] = (),
        text: str | None = None,
        may_call_tools: bool = True,
    ) -> ModelTurn:
        """Send the next user message and return the model's turn.

        Raises `InvestigationStoppedError` if the model can't be reached.
        """
        ...


class Model(Protocol):
    @property
    def name(self) -> str: ...

    def start(
        self, *, system: str, tools: Sequence[ToolSpec], output_schema: dict[str, Any]
    ) -> ModelConversation:
        """Begin a conversation whose last turn is JSON matching `output_schema`."""
        ...
