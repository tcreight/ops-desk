"""The agent's connection to a Desk, over MCP and nothing else (ADR-0004)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from mcp import Client
from mcp.shared.exceptions import ConnectionClosedError, MCPError, RequestTimeoutError
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import ValidationError

from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import ToolSpec
from ops_desk.oncall.records import Incident

READ_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    is_error: bool


class DeskTools(Protocol):
    """What the agent loop needs from a Desk."""

    @property
    def tools(self) -> tuple[ToolSpec, ...]: ...

    async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        """Call one tool. A tool error is an outcome, not an exception.

        Raises `InvestigationStoppedError` if the Desk stops answering.
        """
        ...


def read_only_tools(tools: Iterable[Tool]) -> tuple[ToolSpec, ...]:
    """The tools the agent may use: only those marked read-only.

    The Desk marks all of its tools that way. This is the agent's own half of
    ADR-0002: pointed at some other MCP server, it still can't act.
    """
    return tuple(
        ToolSpec(tool.name, tool.description or "", tool.input_schema)
        for tool in tools
        if tool.annotations is not None and tool.annotations.read_only_hint is True
    )


class DeskConnection:
    """An open connection to a Desk. Get one from `connect_to_desk`."""

    def __init__(self, client: Client, url: str, tools: tuple[ToolSpec, ...]) -> None:
        self._client = client
        self._url = url
        self._tools = tools

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._tools

    async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        known = [tool.name for tool in self._tools]
        if name not in known:
            return ToolOutcome(f"There is no tool '{name}'. Tools: {', '.join(known)}", True)
        try:
            result = await self._client.call_tool(name, dict(arguments))
        except (ConnectionClosedError, RequestTimeoutError) as error:
            raise InvestigationStoppedError(
                f"the Desk at {self._url} stopped answering during {name}: {error}"
            ) from error
        except MCPError as error:
            return ToolOutcome(str(error), True)
        return ToolOutcome(_text_of(result), bool(result.is_error))

    async def get_incident(self, incident_id: str | None) -> Incident:
        """The Incident to investigate. Without an id, the Desk's only one."""
        arguments = {} if incident_id is None else {"incident_id": incident_id}
        try:
            outcome = await self.call("get_incident", arguments)
        except InvestigationStoppedError as error:
            raise CannotInvestigateError(str(error)) from error
        if outcome.is_error:
            # The Desk's own message lists the ids that would have worked.
            raise CannotInvestigateError(f"the Desk gave no Incident: {outcome.text}")
        try:
            return Incident.model_validate_json(outcome.text)
        except ValidationError as error:
            raise CannotInvestigateError(
                f"the Desk at {self._url} returned an Incident the agent can't read: {error}"
            ) from error


@asynccontextmanager
async def connect_to_desk(url: str) -> AsyncGenerator[DeskConnection]:
    """Connect to the Desk whose MCP endpoint is `url`."""
    client = Client(
        url,
        read_timeout_seconds=READ_TIMEOUT_SECONDS,
        # A dropped request raises where it happened, so the Investigation so
        # far can still be recorded.
        keep_open_on_network_error=True,
        # The agent hands results to the model as text; it doesn't rely on
        # their shape.
        validate_tool_results=False,
    )
    # Entered and left by hand. `async with` would wrap any exception raised in
    # the body in the SDK's own ExceptionGroups.
    try:
        await client.__aenter__()
    except Exception as error:
        raise _unreachable(url, error) from error
    try:
        try:
            listed = await client.list_tools()
        except MCPError as error:
            raise _unreachable(url, error) from error
        yield DeskConnection(client, url, read_only_tools(listed.tools))
    finally:
        await client.__aexit__(None, None, None)


def _unreachable(url: str, error: Exception) -> CannotInvestigateError:
    cause: BaseException = error
    while isinstance(cause, BaseExceptionGroup):
        # The SDK nests the one real cause inside its task groups' errors.
        cause = cause.exceptions[0]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return CannotInvestigateError(f"can't reach a Desk at {url}: {cause}")


def _text_of(result: CallToolResult) -> str:
    if result.structured_content is not None and not result.is_error:
        # The same data as the text blocks, without their indentation, and one
        # JSON document even when the tool returns a list.
        return json.dumps(result.structured_content, separators=(",", ":"), ensure_ascii=False)
    return "\n".join(
        block.text if isinstance(block, TextContent) else f"[{block.type} content not shown]"
        for block in result.content
    )
