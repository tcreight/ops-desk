"""The On-call agent's settings and their defaults."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_DESK_URL = "http://127.0.0.1:8000/mcp"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_TOOL_CALLS = 30
# One to read the Incident and one for the model to look into it.
MIN_TOOL_CALLS = 2
# The most the Desk stores for one Investigation (`investigation_report.py` there).
# With more, the run would be paid for and then refused.
MAX_TOOL_CALLS = 1000


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    # Counts every tool call in the record: the opening get_incident, and each
    # one the model asks for, even if it names a tool the Desk doesn't have.
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS

    def __post_init__(self) -> None:
        if not MIN_TOOL_CALLS <= self.max_tool_calls <= MAX_TOOL_CALLS:
            raise ValueError(f"max_tool_calls must be from {MIN_TOOL_CALLS} to {MAX_TOOL_CALLS}")
