"""The On-call agent's spans: one Investigation, its model calls and its tool calls.

They hold what the agent's log lines hold (see `investigation_log.py`), and leave out
the same: arguments, results, prompts and the Finding.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

from opentelemetry.trace import SpanKind

from ops_desk import tracing
from ops_desk.oncall.desk_client import DeskTools, ToolOutcome
from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import Model, ModelConversation, ModelTurn, ToolReply, ToolSpec
from ops_desk.oncall.prices import cost_usd
from ops_desk.oncall.records import Investigation, TokenUsage

_AGENT = "oncall"
# The only provider there is a model for (claude.py).
_PROVIDER = "anthropic"
# The id comes from the Desk. In this form it can't hold a secret or anybody's text.
_INCIDENT_ID = re.compile(r"[A-Z]{1,8}-[0-9]{1,8}")


class InvestigationTrace:
    """The Desk and the model to use inside the Investigation's span."""

    def __init__(self, span: tracing.Span, desk: DeskTools, model: Model) -> None:
        self._span = span
        self.desk = desk
        self.model = model

    def finished(self, investigation: Investigation) -> Investigation:
        found = investigation.finding is not None
        self._span.set("ops_desk.outcome", "finding" if found else "no_finding")
        if not found:
            # The span of the call that ended it says more.
            self._span.fail("no_finding")
        if _INCIDENT_ID.fullmatch(investigation.incident.id):
            self._span.set("ops_desk.incident.id", investigation.incident.id)
        spent = investigation.time_to_diagnose
        self._span.set("ops_desk.tool_calls", spent.tool_calls)
        _set_tokens(self._span, spent.tokens)
        _set_cost(self._span, spent.cost_usd)
        return investigation


@contextmanager
def trace_investigation(desk: DeskTools, model: Model) -> Generator[InvestigationTrace]:
    """The span that all of one Investigation's other spans are inside."""
    if not tracing.is_on():
        yield InvestigationTrace(tracing.Span(None), desk, model)
        return
    with tracing.span(f"invoke_agent {_AGENT}", SpanKind.INTERNAL) as span:
        span.set("gen_ai.operation.name", "invoke_agent")
        span.set("gen_ai.agent.name", _AGENT)
        span.set("gen_ai.request.model", model.name)
        try:
            yield InvestigationTrace(span, _TracedDesk(desk), _TracedModel(model))
        except BaseException as error:
            # No record came back. Without an Incident there was nothing to
            # investigate; anything else went wrong in the agent itself.
            match error:
                case CannotInvestigateError():
                    outcome = "not_started"
                case asyncio.CancelledError():
                    outcome = "interrupted"
                case _:
                    outcome = "crash"
            span.set("ops_desk.outcome", outcome)
            span.fail(type(error).__name__)
            raise


class _TracedDesk:
    """A Desk whose tool calls each have a span."""

    def __init__(self, desk: DeskTools) -> None:
        self._desk = desk

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._desk.tools

    async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        # The model may ask for a tool that doesn't exist, under any name.
        tool = name if any(tool.name == name for tool in self.tools) else "(unknown)"
        with tracing.span(f"tools/call {tool}", SpanKind.CLIENT) as span, _ending_said(span):
            span.set("mcp.method.name", "tools/call")
            span.set("gen_ai.operation.name", "execute_tool")
            span.set("gen_ai.tool.name", tool)
            outcome = await self._desk.call(name, arguments)
            span.set("ops_desk.outcome", "tool_error" if outcome.is_error else "ok")
            if outcome.is_error:
                span.fail("tool_error")
            return outcome


class _TracedModel:
    """A model whose turns each have a span."""

    def __init__(self, model: Model) -> None:
        self._model = model

    @property
    def name(self) -> str:
        return self._model.name

    def start(
        self, *, system: str, tools: Sequence[ToolSpec], output_schema: dict[str, Any]
    ) -> ModelConversation:
        conversation = self._model.start(system=system, tools=tools, output_schema=output_schema)
        return _TracedConversation(conversation, self.name)


class _TracedConversation:
    def __init__(self, conversation: ModelConversation, model: str) -> None:
        self._conversation = conversation
        self._model = model

    async def send(
        self,
        *,
        tool_replies: Sequence[ToolReply] = (),
        text: str | None = None,
        may_call_tools: bool = True,
    ) -> ModelTurn:
        with tracing.span(f"chat {self._model}", SpanKind.CLIENT) as span, _ending_said(span):
            span.set("gen_ai.operation.name", "chat")
            span.set("gen_ai.provider.name", _PROVIDER)
            span.set("gen_ai.request.model", self._model)
            turn = await self._conversation.send(
                tool_replies=tool_replies, text=text, may_call_tools=may_call_tools
            )
            span.set("ops_desk.outcome", "ok" if turn.cut_short is None else "cut_short")
            if turn.cut_short is not None:
                span.fail("cut_short")
            _set_tokens(span, turn.usage)
            _set_cost(span, cost_usd(self._model, turn.usage if turn.billed else TokenUsage()))
            return turn


@contextmanager
def _ending_said(span: tracing.Span) -> Generator[None]:
    """Say on the span how a call ended that didn't return."""
    try:
        yield
    except InvestigationStoppedError as error:
        span.set("ops_desk.outcome", "stopped")
        span.fail(type(error.__cause__ or error).__name__)
        raise
    except asyncio.CancelledError as error:
        span.set("ops_desk.outcome", "interrupted")
        span.fail(type(error).__name__)
        raise
    except BaseException as error:
        span.set("ops_desk.outcome", "crash")
        span.fail(type(error).__name__)
        raise


def _set_tokens(span: tracing.Span, tokens: TokenUsage) -> None:
    span.set("gen_ai.usage.input_tokens", tokens.total_input)
    span.set("gen_ai.usage.cache_read.input_tokens", tokens.cache_read)
    span.set("gen_ai.usage.cache_write.input_tokens", tokens.cache_write)
    span.set("gen_ai.usage.output_tokens", tokens.output)


def _set_cost(span: tracing.Span, cost: Decimal | None) -> None:
    # Left out if the model's price isn't known. Zero would be a claim.
    span.set("ops_desk.cost_usd", float(cost) if cost is not None else None)
