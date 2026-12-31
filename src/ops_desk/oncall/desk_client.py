"""The agent's connection to a Desk, over MCP and nothing else (ADR-0004)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol, cast

from mcp import Client
from mcp.client.oauth import OAuthError
from mcp.shared.exceptions import ConnectionClosedError, MCPError, RequestTimeoutError
from mcp.types import INVALID_PARAMS, CallToolResult, TextContent, Tool

from ops_desk.oncall.desk_login import DeskLogin
from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import ToolSpec
from ops_desk.oncall.send_traceparent import with_traceparent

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

        Raises `InvestigationStoppedError` if the Desk stops answering or
        starts refusing.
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

    def __init__(
        self, client: Client, url: str, tools: tuple[ToolSpec, ...], login: DeskLogin | None
    ) -> None:
        self._client = client
        self._url = url
        self._tools = tools
        self._login = login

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
        except OAuthError as error:
            # The token ran out and couldn't be renewed. Ends the Investigation
            # but keeps its record.
            reason = self._login.explain(error) if self._login else str(error)
            raise InvestigationStoppedError(
                f"the login to the Desk at {self._url} stopped working during {name}: {reason}"
            ) from error
        except MCPError as error:
            if error.code == INVALID_PARAMS:
                # About the arguments, so the model can put it right.
                return ToolOutcome(str(error), True)
            # The Desk, or something in front of it, refused the request or broke.
            # Going on would end in a Finding on partial evidence.
            reason = _refusal(self._url, self._login, error) or (
                f"the Desk at {self._url} stopped working: {error}"
            )
            raise InvestigationStoppedError(f"{reason} (during {name})") from error
        return ToolOutcome(_text_of(result), bool(result.is_error))


@asynccontextmanager
async def connect_to_desk(
    url: str, login: DeskLogin | None = None
) -> AsyncGenerator[DeskConnection]:
    """Connect to the Desk whose MCP endpoint is `url`, logging in if it asks for that."""
    client = Client(
        url,
        auth=with_traceparent(login.auth if login is not None else None),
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
        if login is not None:
            await login.prepare()
        await client.__aenter__()
    except Exception as error:
        raise _cannot_connect(url, login, error) from error
    try:
        try:
            listed = await client.list_tools()
        except (MCPError, OAuthError) as error:
            raise _cannot_connect(url, login, error) from error
        if login is not None:
            login.stop_asking()
        yield DeskConnection(client, url, read_only_tools(listed.tools), login)
    finally:
        await client.__aexit__(None, None, None)


def _cannot_connect(url: str, login: DeskLogin | None, error: Exception) -> CannotInvestigateError:
    cause: BaseException = error
    while isinstance(cause, BaseExceptionGroup):
        # The SDK nests the one real cause inside its task groups' errors.
        cause = cause.exceptions[0]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if isinstance(cause, OAuthError):
        reason = login.explain(cause) if login else str(cause)
        return CannotInvestigateError(f"can't log in to the Desk at {url}: {reason}")
    if isinstance(cause, MCPError):
        refusal = _refusal(url, login, cause)
        if refusal is not None:
            return CannotInvestigateError(refusal)
    return CannotInvestigateError(f"can't reach a Desk at {url}: {cause}")


def _refusal(url: str, login: DeskLogin | None, error: MCPError) -> str | None:
    """What to tell the person if the Desk was reached and said no, or else None."""
    # The Desk puts the HTTP status here, and only when it refuses.
    data = cast(object, error.data)
    status = cast(dict[str, Any], data).get("status") if isinstance(data, dict) else None
    if status is None:
        return None
    if status == 403 and login is not None:
        return f"the Desk at {url} refused this login: {error.message} {login.after_refusal()}"
    return f"the Desk at {url} refused: {error.message}"


def _text_of(result: CallToolResult) -> str:
    if result.structured_content is not None and not result.is_error:
        # The same data as the text blocks, without their indentation, and one
        # JSON document even when the tool returns a list.
        return json.dumps(result.structured_content, separators=(",", ":"), ensure_ascii=False)
    return "\n".join(
        block.text if isinstance(block, TextContent) else f"[{block.type} content not shown]"
        for block in result.content
    )
