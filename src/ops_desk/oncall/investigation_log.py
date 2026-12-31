"""What the On-call agent logs about an Investigation.

It logs no arguments, results or Finding: those are the Investigation itself,
which the agent prints. They can hold anything the model or the Desk wrote.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal

from ops_desk.logs import get_logger
from ops_desk.oncall.errors import InvestigationStoppedError
from ops_desk.oncall.model import ToolSpec
from ops_desk.oncall.records import Investigation, ToolCall

_log = get_logger(__name__)

# "stopped": the Desk went away or refused, which ends the Investigation. A
# "tool_error" may be the model's mistake or a crash in the Desk: the Desk tells
# a client only that the call failed, and logs which it was.
type CallOutcome = Literal["ok", "tool_error", "stopped", "interrupted"]


def log_tool_call(call: ToolCall, outcome: CallOutcome, tools: Sequence[ToolSpec]) -> None:
    known = any(tool.name == call.name for tool in tools)
    _log.log(
        logging.WARNING if outcome == "stopped" else logging.INFO,
        "tool call",
        # The model may ask for a tool that doesn't exist, under any name.
        tool=call.name if known else "(unknown)",
        outcome=outcome,
        seconds=round(call.seconds, 4),
    )


def log_stopped(error: InvestigationStoppedError) -> None:
    """Say what kind of thing ended the Investigation without a Finding.

    A warning, so that it shows by default. What the error says is in the record,
    and may quote the model or its API. The log has only the type and place of it
    and of what caused it.
    """
    _log.warning(
        "investigation stopped",
        error_type=type(error.__cause__ or error).__name__,
        exc_info=error,
    )


def log_finished(investigation: Investigation) -> None:
    spent = investigation.time_to_diagnose
    _log.info(
        "investigation finished",
        outcome="finding" if investigation.finding is not None else "no_finding",
        model=investigation.model,
        tool_calls=spent.tool_calls,
        input_tokens=spent.tokens.total_input,
        output_tokens=spent.tokens.output,
        cost_usd=float(spent.cost_usd) if spent.cost_usd is not None else None,
        seconds=round(spent.wall_seconds, 4),
    )
