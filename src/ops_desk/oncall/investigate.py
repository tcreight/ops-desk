"""The agent loop: call Desk tools until the model can write its Finding."""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import ValidationError

from ops_desk.oncall.config import AgentConfig
from ops_desk.oncall.desk_client import DeskTools, ToolOutcome
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import Model, ModelTurn, ToolReply, ToolRequest
from ops_desk.oncall.prices import cost_usd
from ops_desk.oncall.prompt import LIMIT_REACHED_NOTE, NOT_RUN, SYSTEM_PROMPT, opening_message
from ops_desk.oncall.records import (
    Finding,
    Incident,
    Investigation,
    TimeToDiagnose,
    TokenUsage,
    ToolCall,
)

type Clock = Callable[[], float]


async def investigate(
    incident: Incident,
    desk: DeskTools,
    model: Model,
    config: AgentConfig,
    clock: Clock = time.monotonic,
) -> Investigation:
    """Run one Investigation. Always returns its record, even when it fails."""
    started = clock()
    run = _Run(desk, config.max_tool_calls, clock)
    finding: Finding | None = None
    failure: str | None = None
    try:
        finding = await run.diagnose(incident, model)
    except InvestigationStoppedError as error:
        failure = str(error)
    return Investigation(
        incident=incident,
        model=model.name,
        max_tool_calls=config.max_tool_calls,
        tool_calls=tuple(run.tool_calls),
        finding=finding,
        failure=failure,
        time_to_diagnose=TimeToDiagnose(
            tool_calls=len(run.tool_calls),
            tokens=run.tokens,
            cost_usd=cost_usd(model.name, run.tokens),
            wall_seconds=clock() - started,
        ),
    )


class _Run:
    """What an Investigation has done so far, kept even if it then fails."""

    def __init__(self, desk: DeskTools, max_tool_calls: int, clock: Clock) -> None:
        self._desk = desk
        self._max_tool_calls = max_tool_calls
        self._clock = clock
        self.tool_calls: list[ToolCall] = []
        self.tokens = TokenUsage()

    async def diagnose(self, incident: Incident, model: Model) -> Finding:
        conversation = model.start(
            system=SYSTEM_PROMPT,
            tools=self._desk.tools,
            answer_schema=Finding.model_json_schema(),
        )
        turn = self._count(
            await conversation.send(text=opening_message(incident, self._max_tool_calls))
        )
        while turn.tool_requests:
            if self._at_limit():
                # It was told to stop and given no tools to call.
                raise InvestigationStoppedError(
                    "the model kept asking for tools after the tool-call limit"
                )
            replies = [await self._answer(request) for request in turn.tool_requests]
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
        return _read_finding(turn.text)

    def _at_limit(self) -> bool:
        return len(self.tool_calls) >= self._max_tool_calls

    def _count(self, turn: ModelTurn) -> ModelTurn:
        self.tokens += turn.usage
        if turn.cut_short is not None:
            # Checked before its tool requests: they may be cut off too.
            raise InvestigationStoppedError(turn.cut_short)
        return turn

    async def _answer(self, request: ToolRequest) -> ToolReply:
        if self._at_limit():
            # Every request needs a reply, even one that never reached the Desk.
            return ToolReply(request.id, NOT_RUN, is_error=True)
        started = self._clock()
        try:
            outcome = await self._desk.call(request.name, request.arguments)
        except InvestigationStoppedError as error:
            self._record(request, ToolOutcome(str(error), is_error=True), started)
            raise
        self._record(request, outcome, started)
        return ToolReply(request.id, outcome.text, outcome.is_error)

    def _record(self, request: ToolRequest, outcome: ToolOutcome, started: float) -> None:
        self.tool_calls.append(
            ToolCall(
                name=request.name,
                arguments=request.arguments,
                result=outcome.text,
                is_error=outcome.is_error,
                seconds=self._clock() - started,
            )
        )


def _read_finding(text: str) -> Finding:
    try:
        return Finding.model_validate_json(text)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'answer'}: {problem['msg']}"
            for problem in error.errors()
        )
        raise InvestigationStoppedError(
            f"the model's answer is not a Finding: {problems}"
        ) from error
