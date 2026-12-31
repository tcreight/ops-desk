"""The On-call agent's settings and their defaults."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_DESK_URL = "http://127.0.0.1:8000/mcp"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_TOOL_CALLS = 30


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    # Tool calls sent to the Desk, not model turns: one turn can ask for several.
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS

    def __post_init__(self) -> None:
        if self.max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")
