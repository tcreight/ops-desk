"""Turn a stored Investigation into what the replay pages show.

A tool's result is thousands of characters of JSON. A reader wants to know what the
agent looked at and what it saw, so each tool call gets a sentence, a summary and, for
a metric, a small chart. The result itself is there too, laid out for reading.

All of it comes from a client, so nothing here trusts its shape: what can't be read as
expected is shown as it is, without a summary. The templates do the escaping.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast

from pydantic import ValidationError

from ops_desk.desk.investigation_reader import StoredInvestigation, StoredToolCall
from ops_desk.lab.telemetry import LogSearchResult, MetricSeries

# For everything the model wrote in one Investigation. The agent allows a turn 16,000
# tokens, and real ones use a small part of that.
MOST_PROSE_CHARACTERS = 100_000
CUT = " … (cut here, because it is too long for this page)"
_LONGEST_IN_A_SENTENCE = 80


# --- Numbers and times ---------------------------------------------------------------


def cost(usd: Decimal | None) -> str:
    if usd is None:
        return "unknown"
    if usd == 0:
        return "$0"
    if usd < Decimal("0.001"):
        return "under $0.001"
    return f"${usd:,.3f}" if usd < 1 else f"${usd:,.2f}"


def duration(seconds: float) -> str:
    if seconds < 0.01:
        return "under 0.01 s"
    if seconds < 1:
        return f"{seconds:.2f} s"
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {rest} s"
    return f"{minutes // 60:,} h {minutes % 60} min"


def moment(at: datetime) -> str:
    at = at.astimezone(UTC)
    return f"{at.day} {at:%b %Y, %H:%M} UTC"


def hour(at: datetime) -> str:
    """Short, for the ends of a chart. The page gives the year elsewhere."""
    at = at.astimezone(UTC)
    return f"{at.day} {at:%b, %H:%M}"


def day(at: datetime) -> str:
    at = at.astimezone(UTC)
    return f"{at.day} {at:%b %Y}"


def size(count: int) -> str:
    return f"{count} bytes" if count < 1000 else f"{count / 1000:,.1f} kB"


def is_scripted(model: str) -> bool:
    """Whether the model's side was written by hand, as in `tests/replay_demo.py`."""
    return model.lower().startswith("scripted")


def shortened(text: str, longest: int) -> str:
    """The start of `text`, on one line, for a place that links to the rest."""
    text = " ".join(text.split())
    if len(text) <= longest:
        return text
    start = text[:longest]
    # Back to the end of a word, unless it is one enormous word.
    return (start.rpartition(" ")[0] or start).rstrip(",;:") + " …"


# --- One tool call -------------------------------------------------------------------


def _value(arguments: Mapping[str, Any], name: str, otherwise: str) -> str:
    value = arguments.get(name)
    return otherwise if value is None else shortened(str(value), _LONGEST_IN_A_SENTENCE)


def _searched(arguments: Mapping[str, Any]) -> str:
    text = _value(arguments, "text", "")
    return f"Searched the logs of {_value(arguments, 'subject', 'the whole Lab')}" + (
        f" for “{text}”" if text else ""
    )


# What each Desk tool does, for a reader who has never seen it. A test checks that none
# is missing. A tool that isn't here, such as one the model made up, gets its bare name.
SENTENCES: Mapping[str, Callable[[Mapping[str, Any]], str]] = {
    "get_incident": lambda _: "Read the Incident",
    "list_hosts": lambda _: "Listed the hosts",
    "list_containers": lambda _: "Listed the containers",
    "get_host": lambda given: f"Looked up the host {_value(given, 'name', '(none named)')}",
    "get_container": lambda given: (
        f"Looked up the container {_value(given, 'name', '(none named)')}"
    ),
    "get_gpu_status": lambda given: f"Checked the GPUs in {_value(given, 'host', '(no host)')}",
    "get_metric_series": lambda given: (
        f"Read {_value(given, 'metric', 'a metric')} for {_value(given, 'subject', '(no subject)')}"
    ),
    "search_logs": _searched,
}

_COUNTED = {
    "list_hosts": ("host", "hosts"),
    "list_containers": ("container", "containers"),
    "get_gpu_status": ("GPU", "GPUs"),
}

# The chart's own units. The page stretches it to fit.
CHART_WIDTH, CHART_HEIGHT = 600, 80


@dataclass(frozen=True)
class Chart:
    """A metric over time, as an SVG polyline."""

    label: str
    points: str
    # Where the Incident fired, if that is within the chart.
    fired_x: float | None
    # What the bottom and the top of the chart stand for.
    bottom: str
    top: str
    start: str
    end: str


@dataclass(frozen=True)
class CallView:
    position: int
    sentence: str
    # As in code: the tool and its arguments.
    code: str
    seconds: float
    is_error: bool
    summary: str | None
    chart: Chart | None
    # Laid out for reading, and all of it. None if it has only a page of its own.
    result: str | None
    is_reworded: bool
    result_size: str


def _call_view(call: StoredToolCall, fired_at: datetime) -> CallView:
    describe = SENTENCES.get(call.name)
    if call.arguments is None:
        sentence, code = f"Called {call.name}", f"{call.name}(…)"
    else:
        given = ", ".join(
            f"{name}={json.dumps(value, ensure_ascii=False)}"
            for name, value in call.arguments.items()
        )
        sentence = describe(call.arguments) if describe else f"Called {call.name}"
        code = f"{call.name}({given})"
    summary, chart, result = None, None, call.result
    if result is not None and not call.is_error:
        try:
            summary, chart, result = _laid_out(call.name, result, fired_at)
            # Half of a character, which JSON can hold and a page can't.
            f"{summary}{chart}{result}".encode()
        except ValueError, OverflowError, RecursionError:
            # Such as a time with no equivalent in UTC. The text itself can always be shown.
            summary, chart, result = None, None, call.result
    return CallView(
        position=call.position,
        sentence=sentence,
        code=code,
        seconds=call.seconds,
        is_error=call.is_error,
        summary=summary,
        chart=chart,
        result=result,
        is_reworded=call.is_reworded,
        result_size=size(call.result_bytes),
    )


def _laid_out(tool: str, text: str, fired_at: datetime) -> tuple[str | None, Chart | None, str]:
    if (series := _read(MetricSeries, tool == "get_metric_series", text)) is not None:
        return _about_a_series(series, fired_at)
    if (found := _read(LogSearchResult, tool == "search_logs", text)) is not None:
        summary, lines = _about_logs(found)
    else:
        summary, lines = _about_json(tool, text)
    return summary, None, lines


def _read[Result: (MetricSeries, LogSearchResult)](
    kind: type[Result], expected: bool, text: str
) -> Result | None:
    if not expected:
        return None
    try:
        return kind.model_validate_json(text)
    except ValidationError:
        # From a Desk with another version of the tool, or not from a Desk at all.
        return None


def _about_a_series(
    series: MetricSeries, fired_at: datetime
) -> tuple[str | None, Chart | None, str]:
    text = "\n".join(
        [f"{series.metric} of {series.subject}, in {series.unit}"]
        + [f"{_stamp(point.at)}  {point.value:g}" for point in series.points]
    )
    values = [point.value for point in series.points]
    if not values:
        return "No samples", None, text
    low, high = min(values), max(values)
    summary = (
        f"{_count(len(values), 'sample', 'samples')} in {series.unit}:"
        f" lowest {low:g}, highest {high:g}, last {values[-1]:g}"
    )
    first, last = series.points[0].at, series.points[-1].at
    seconds = (last - first).total_seconds()
    # From zero, or a healthy metric's jitter would look like a mountain range.
    bottom = min(low, 0.0)
    height = high - bottom
    if len(values) < 2 or seconds <= 0 or not math.isfinite(height):
        return summary, None, text

    def x(at: datetime) -> float:
        return round((at - first).total_seconds() / seconds * CHART_WIDTH, 1)

    def y(value: float) -> float:
        # Room for the line's own width. All zeros is a line along the bottom.
        share = (value - bottom) / height if height > 0 else 0.0
        return round(CHART_HEIGHT - 4 - share * (CHART_HEIGHT - 8), 1)

    chart = Chart(
        label=f"Chart of {series.metric} for {series.subject}. {summary}.",
        points=" ".join(f"{x(point.at)},{y(point.value)}" for point in series.points),
        fired_x=x(fired_at) if first <= fired_at <= last else None,
        bottom=f"{bottom:g}",
        # Nothing rises above the bottom, as with all zeros: its own number is enough.
        top=f"{high:g}" if height > 0 else "",
        start=hour(first),
        end=hour(last),
    )
    return summary, chart, text


def _about_logs(found: LogSearchResult) -> tuple[str, str]:
    if not found.lines:
        return "No log line matched", "(no lines)"
    levels = Counter(line.level for line in found.lines)
    notable = [
        _count(levels[level], one, many)
        for level, one, many in (
            ("error", "error", "errors"),
            ("warning", "warning", "warnings"),
        )
        if levels[level]
    ]
    summary = _count(len(found.lines), "log line", "log lines")
    if notable:
        summary += f", with {' and '.join(notable)}"
    text = "\n".join(
        f"{_stamp(line.at)}  {line.level:<7}  {line.subject}  {line.source}: {line.message}"
        for line in found.lines
    )
    return summary, text


def _about_json(tool: str, text: str) -> tuple[str | None, str]:
    """One line for each item. Not `indent`, which could make deep nesting enormous."""
    parsed: object = json.loads(text)
    if not isinstance(parsed, dict):
        return None, text
    fields = cast(dict[str, object], parsed)
    if isinstance(items := fields.get("result"), list):
        rows = cast(list[object], items)
        summary = _count(len(rows), *_COUNTED[tool]) if tool in _COUNTED else None
        return summary, "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) or "[]"
    lines = [f"{name}: {json.dumps(value, ensure_ascii=False)}" for name, value in fields.items()]
    return None, "\n".join(lines) or "{}"


def _stamp(at: datetime) -> str:
    return f"{at.astimezone(UTC):%Y-%m-%d %H:%M:%S}"


def _count(number: int, one: str, many: str) -> str:
    return f"{number:,} {one if number == 1 else many}"


# --- The whole page ------------------------------------------------------------------


@dataclass(frozen=True)
class TurnView:
    remark: str | None
    calls: list[CallView]


@dataclass(frozen=True)
class ReplayView:
    incident_summary: str
    diagnosis: str | None
    failure: str | None
    evidence: list[str]
    recommended_actions: list[str]
    turns: list[TurnView]
    used_every_tool_call: bool


class _Prose:
    """Lets the model's text through until there is too much of it for one page."""

    def __init__(self) -> None:
        self._left = MOST_PROSE_CHARACTERS

    def take(self, text: str) -> str:
        kept = text[: self._left]
        self._left -= len(kept)
        return kept if len(kept) == len(text) else kept + CUT


def replay_view(stored: StoredInvestigation) -> ReplayView:
    take = _Prose().take
    calls: dict[int, list[CallView]] = {}
    for call in stored.calls:
        calls.setdefault(call.turn, []).append(_call_view(call, stored.fired_at))
    return ReplayView(
        incident_summary=take(stored.incident_summary),
        diagnosis=None if stored.diagnosis is None else take(stored.diagnosis),
        failure=None if stored.failure is None else take(stored.failure),
        evidence=[take(item) for item in stored.evidence],
        recommended_actions=[take(item) for item in stored.recommended_actions],
        # A remark can be in a turn without tool calls: the last one, or one whose calls
        # were never made.
        turns=[
            TurnView(
                remark=take(stored.remarks[turn]) if turn in stored.remarks else None,
                calls=calls.get(turn, []),
            )
            for turn in sorted(calls.keys() | stored.remarks.keys())
        ],
        used_every_tool_call=stored.tool_calls >= stored.max_tool_calls,
    )
