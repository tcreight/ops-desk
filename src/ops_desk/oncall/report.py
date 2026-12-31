"""Print an Investigation for a person to read."""

from __future__ import annotations

import json
from collections.abc import Iterator

from ops_desk.oncall.records import Finding, Incident, Investigation, TimeToDiagnose, ToolCall


def render(investigation: Investigation) -> str:
    return "\n".join(_lines(investigation)) + "\n"


def _lines(investigation: Investigation) -> Iterator[str]:
    yield _incident_line(investigation.incident)
    yield ""
    yield "# Tool calls"
    yield ""
    if not investigation.tool_calls:
        yield "None."
    remarks = {remark.turn: remark.text for remark in investigation.remarks}
    for number, call in enumerate(investigation.tool_calls, start=1):
        if (remark := remarks.pop(call.turn, None)) is not None:
            yield f"The model wrote: {remark}"
        yield _tool_call_line(number, call)
    # With the Finding, or with calls that were never made.
    yield from (f"The model wrote: {remark}" for remark in remarks.values())
    yield ""
    yield "# Finding"
    yield ""
    if investigation.finding is not None:
        yield from _finding_lines(investigation.finding)
        if investigation.used_every_tool_call:
            yield ""
            yield (
                f"Note: the agent used all {investigation.max_tool_calls} tool calls it was "
                "allowed, so it may have stopped before it was finished."
            )
    else:
        yield f"No Finding: {investigation.failure}"
    yield ""
    yield "# Time to diagnose"
    yield ""
    yield from _time_lines(investigation.model, investigation.time_to_diagnose)


def _incident_line(incident: Incident) -> str:
    about = f", about {incident.subject}" if incident.subject else ""
    return (
        f"Incident {incident.id}: {incident.summary} (fired {incident.fired_at.isoformat()}{about})"
    )


def _tool_call_line(number: int, call: ToolCall) -> str:
    arguments = ", ".join(
        f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in call.arguments.items()
    )
    line = f"{number}. {call.name}({arguments}) [{call.seconds:.2f} s]"
    return f"{line} error: {call.result}" if call.is_error else line


def _finding_lines(finding: Finding) -> Iterator[str]:
    yield "## Diagnosis"
    yield ""
    yield finding.diagnosis
    yield ""
    yield "## Evidence"
    yield ""
    yield from (f"- {item}" for item in finding.evidence)
    if not finding.evidence:
        yield "None given."
    yield ""
    yield "## Recommended actions"
    yield ""
    yield from (f"{number}. {item}" for number, item in enumerate(finding.recommended_actions, 1))
    if not finding.recommended_actions:
        yield "None."


def _time_lines(model: str, spent: TimeToDiagnose) -> Iterator[str]:
    tokens = spent.tokens
    cost = (
        f"unknown (no price on record for {model})"
        if spent.cost_usd is None
        else f"${spent.cost_usd:.4f}"
    )
    yield f"Model:         {model}"
    yield f"Tool calls:    {spent.tool_calls}"
    yield (
        f"Input tokens:  {tokens.total_input:,} "
        f"({tokens.cache_read:,} read from cache, {tokens.cache_write:,} written to it)"
    )
    yield f"Output tokens: {tokens.output:,}"
    yield f"Cost:          {cost}"
    yield f"Wall time:     {spent.wall_seconds:.1f} s"
