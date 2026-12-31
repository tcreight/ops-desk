"""The agent loop: call Desk tools until the model can write its Finding."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from ops_desk.oncall.config import AgentConfig
from ops_desk.oncall.desk_client import DeskTools, ToolOutcome
from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.investigation_log import (
    CallOutcome,
    log_finished,
    log_stopped,
    log_tool_call,
)
from ops_desk.oncall.investigation_trace import trace_investigation
from ops_desk.oncall.model import Model, ModelTurn, ToolReply, ToolRequest
from ops_desk.oncall.prices import cost_usd
from ops_desk.oncall.prompt import LIMIT_REACHED_NOTE, NOT_RUN, SYSTEM_PROMPT, opening_message
from ops_desk.oncall.records import (
    Finding,
    Incident,
    Investigation,
    Remark,
    TimeToDiagnose,
    TokenUsage,
    ToolCall,
    printable,
)

type Clock = Callable[[], float]


async def investigate(
    incident_id: str | None,
    desk: DeskTools,
    model: Model,
    config: AgentConfig,
    clock: Clock = time.monotonic,
) -> Investigation:
    """Read an Incident from the Desk and run one Investigation of it.

    Without an id, it takes the Desk's only Incident. If there is no such
    Incident, no Investigation starts and it raises `CannotInvestigateError`.
    Once one has started, it always returns the record, even if the
    Investigation fails or is cancelled, because the tool calls and tokens were
    spent either way. Reading the Incident is the record's first tool call.
    """
    with trace_investigation(desk, model) as trace:
        return trace.finished(
            await _investigate(incident_id, trace.desk, trace.model, config, clock)
        )


async def _investigate(
    incident_id: str | None, desk: DeskTools, model: Model, config: AgentConfig, clock: Clock
) -> Investigation:
    started = clock()
    progress = _Progress(desk, config.max_tool_calls, clock)
    incident = await progress.read_incident(incident_id)
    finding: Finding | None = None
    failure: str | None = None
    try:
        finding = await progress.diagnose(incident, model)
    except InvestigationStoppedError as error:
        failure = str(error)
        log_stopped(error)
    except asyncio.CancelledError:
        # Ctrl-C arrives as a cancellation (asyncio.run). Taking it back lets
        # the record reach the caller.
        failure = "interrupted before it finished"
        if (task := asyncio.current_task()) is not None:
            task.uncancel()
    investigation = Investigation(
        incident=incident,
        model=model.name,
        max_tool_calls=config.max_tool_calls,
        tool_calls=tuple(progress.tool_calls),
        remarks=tuple(progress.remarks),
        finding=finding,
        failure=failure,
        time_to_diagnose=TimeToDiagnose(
            tool_calls=len(progress.tool_calls),
            tokens=progress.tokens,
            cost_usd=cost_usd(model.name, progress.billed_tokens),
            wall_seconds=clock() - started,
        ),
    )
    log_finished(investigation)
    return investigation


class _Progress:
    """What an Investigation has done so far, kept even if it then fails."""

    def __init__(self, desk: DeskTools, max_tool_calls: int, clock: Clock) -> None:
        self._desk = desk
        self._max_tool_calls = max_tool_calls
        self._clock = clock
        self._turn = 0
        self.tool_calls: list[ToolCall] = []
        self.remarks: list[Remark] = []
        self.tokens = TokenUsage()
        self.billed_tokens = TokenUsage()

    async def read_incident(self, incident_id: str | None) -> Incident:
        arguments = {} if incident_id is None else {"incident_id": incident_id}
        try:
            outcome = await self._call("get_incident", arguments)
        except InvestigationStoppedError as error:
            raise CannotInvestigateError(str(error)) from error
        if outcome.is_error:
            # The Desk's own message lists the ids that would have worked.
            raise CannotInvestigateError(f"the Desk gave no Incident: {outcome.text}")
        try:
            return Incident.model_validate_json(outcome.text)
        except ValidationError as error:
            raise CannotInvestigateError(
                f"the Desk returned an Incident the agent can't read: {error}"
            ) from error

    async def diagnose(self, incident: Incident, model: Model) -> Finding:
        conversation = model.start(
            system=SYSTEM_PROMPT,
            tools=self._desk.tools,
            output_schema=Finding.model_json_schema(),
        )
        tool_calls_left = self._max_tool_calls - len(self.tool_calls)
        turn = self._count(await conversation.send(text=opening_message(incident, tool_calls_left)))
        while turn.tool_requests:
            if self._at_limit():
                # It was told to stop and given no tools to call.
                raise InvestigationStoppedError(
                    "the model kept asking for tools after the tool-call limit"
                )
            replies = [await self._reply_to(request) for request in turn.tool_requests]
            # The model always gets one last turn without tools, so running out
            # still ends in a Finding that says what it rests on.
            at_limit = self._at_limit()
            turn = self._count(
                await conversation.send(
                    tool_replies=replies,
                    text=LIMIT_REACHED_NOTE if at_limit else None,
                    may_call_tools=not at_limit,
                )
            )
        try:
            return _read_finding(turn.text)
        except InvestigationStoppedError:
            # It was paid for, and may well say what the model made of it all.
            self._remark(turn.text)
            raise

    def _at_limit(self) -> bool:
        return len(self.tool_calls) >= self._max_tool_calls

    def _count(self, turn: ModelTurn) -> ModelTurn:
        self.tokens += turn.usage
        if turn.billed:
            self.billed_tokens += turn.usage
        if turn.cut_short is not None:
            # Checked before its tool requests: they may be cut off too.
            raise InvestigationStoppedError(turn.cut_short)
        self._turn += 1
        self._remark(turn.remark)
        return turn

    def _remark(self, text: str) -> None:
        """Keep it as this turn's remark, after any there already is: a turn has only one."""
        if not (text := printable(text)):
            return
        if self.remarks and self.remarks[-1].turn == self._turn:
            text = f"{self.remarks.pop().text}\n\n{text}"
        self.remarks.append(Remark(turn=self._turn, text=text))

    async def _reply_to(self, request: ToolRequest) -> ToolReply:
        if self._at_limit():
            # Every request needs a reply, even one that never reached the Desk.
            return ToolReply(request.id, NOT_RUN, is_error=True)
        outcome = await self._call(request.name, request.arguments)
        return ToolReply(request.id, outcome.text, outcome.is_error)

    async def _call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        """Call a Desk tool and record it, whichever way it ends."""
        started = self._clock()
        # Stands unless the call finishes, so an interrupted one is recorded too.
        outcome = ToolOutcome("interrupted", is_error=True)
        ended: CallOutcome = "interrupted"
        try:
            outcome = await self._desk.call(name, arguments)
            ended = "tool_error" if outcome.is_error else "ok"
        except InvestigationStoppedError as error:
            outcome = ToolOutcome(str(error), is_error=True)
            ended = "stopped"
            raise
        finally:
            call = ToolCall(
                turn=self._turn,
                name=name,
                arguments=arguments,
                result=outcome.text,
                is_error=outcome.is_error,
                seconds=self._clock() - started,
            )
            self.tool_calls.append(call)
            log_tool_call(call, ended, self._desk.tools)
        return outcome


def _read_finding(text: str) -> Finding:
    try:
        return Finding.model_validate_json(text)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'Finding'}: {problem['msg']}"
            for problem in error.errors()
        )
        raise InvestigationStoppedError(
            f"the model ended without a valid Finding: {problems}"
        ) from error
