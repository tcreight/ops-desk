"""A model that follows a script, so tests make no network model calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ops_desk.oncall.model import ModelTurn, ToolReply, ToolRequest, ToolSpec
from ops_desk.oncall.records import Finding, TokenUsage

DEFAULT_USAGE = TokenUsage(uncached_input=10, cache_write=200, cache_read=1000, output=50)

NOTHING_WRONG = Finding(
    evidence=["Every reading is steady."], diagnosis="Nothing is wrong.", recommended_actions=[]
)


def asks(
    *calls: tuple[str, dict[str, Any]], usage: TokenUsage = DEFAULT_USAGE, remark: str = ""
) -> ModelTurn:
    """A turn that asks for these tool calls."""
    requests = tuple(
        ToolRequest(f"call-{number}", name, arguments)
        for number, (name, arguments) in enumerate(calls, start=1)
    )
    return ModelTurn(text="", usage=usage, tool_requests=requests, remark=remark)


def concludes(finding: Finding = NOTHING_WRONG, usage: TokenUsage = DEFAULT_USAGE) -> ModelTurn:
    """A turn that ends the Investigation with `finding`."""
    return ModelTurn(text=finding.model_dump_json(), usage=usage)


@dataclass(frozen=True)
class Sent:
    """One message the agent sent to the model."""

    tool_replies: tuple[ToolReply, ...]
    text: str | None
    may_call_tools: bool


@dataclass
class ScriptedModel:
    """Plays its turns in order. Also stands in for its one conversation."""

    # An exception in the script is raised instead of returning a turn.
    script: Sequence[ModelTurn | Exception]
    name: str = "claude-sonnet-5-5"
    system: str = ""
    tools: tuple[ToolSpec, ...] = ()
    output_schema: dict[str, Any] = field(default_factory=dict[str, Any])
    sent: list[Sent] = field(default_factory=list[Sent])

    def start(
        self, *, system: str, tools: Sequence[ToolSpec], output_schema: dict[str, Any]
    ) -> ScriptedModel:
        self.system = system
        self.tools = tuple(tools)
        self.output_schema = output_schema
        return self

    async def send(
        self,
        *,
        tool_replies: Sequence[ToolReply] = (),
        text: str | None = None,
        may_call_tools: bool = True,
    ) -> ModelTurn:
        self.sent.append(Sent(tuple(tool_replies), text, may_call_tools))
        turn = self.script[len(self.sent) - 1]
        if isinstance(turn, Exception):
            raise turn
        return turn


# The run in sample_report.txt. The Desk's answers are real; these turns, their
# token counts and the Finding are written by hand.
_PVE_3_LATENCY = {"subject": "pve-3", "metric": "disk_io_latency_ms"}
SAMPLE_SCRIPT = (
    asks(
        ("get_metric_series", _PVE_3_LATENCY),
        ("search_logs", {"subject": "pve-3"}),
        ("list_containers", {}),
        usage=TokenUsage(uncached_input=3, cache_write=4100, output=310),
    ),
    asks(
        ("get_metric_series", {"subject": "pve-3", "metric": "disk_reallocated_sectors"}),
        ("get_metric_series", {"subject": "pve-2", "metric": "disk_io_latency_ms"}),
        usage=TokenUsage(uncached_input=3, cache_write=5200, cache_read=4100, output=240),
    ),
    concludes(
        Finding(
            evidence=[
                "Disk I/O latency on pve-3 held at 5 to 7 ms until 2026-11-30T18:00Z, then "
                "climbed to 308.3 ms at 2026-12-01T03:00Z.",
                "Reallocated sectors on pve-3 rose from 2 to 86 over the same hours.",
                "The kernel on pve-3 has logged repeated read I/O errors on sda since "
                "2026-11-30T19:46Z, and smartd reports 33 unreadable (pending) sectors.",
                "pve-2, the same kind of host, never went above 3.4 ms.",
            ],
            diagnosis="The disk sda in pve-3 is failing. Confidence is high: latency, sector "
            "counts and kernel errors all worsen together, and only on this host. The "
            "database, cache, media and backups containers run there and are at risk.",
            recommended_actions=[
                "Check that the latest backups are good and are stored somewhere other than pve-3.",
                "Move the database, cache, media and backups containers to another node.",
                "Replace sda in pve-3.",
            ],
        ),
        usage=TokenUsage(uncached_input=3, cache_write=2600, cache_read=9300, output=620),
    ),
)
