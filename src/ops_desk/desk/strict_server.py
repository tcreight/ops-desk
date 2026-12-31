"""An MCP server that refuses arguments its tools don't declare.

The SDK drops an undeclared argument without a word, so
`list_containers(host="gpu-1")` would return every container and the caller
would believe the filter had worked. A question the Desk can't answer as asked
must fail loudly instead (ADR-0006).
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, Tool

from ops_desk.desk.tool_log import logged_tool_call


class StrictMCPServer(MCPServer[Any]):
    """An `MCPServer` that logs and traces each call, and accepts only a tool's declared arguments."""

    async def list_tools(self) -> list[Tool]:
        # Say so in the schema too, so a client can catch the mistake itself.
        return [
            tool.model_copy(
                update={"input_schema": {**tool.input_schema, "additionalProperties": False}}
            )
            for tool in await super().list_tools()
        ]

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = next((tool for tool in await self.list_tools() if tool.name == name), None)
        meta = context.request_context.meta if context else None
        with logged_tool_call(tool.name if tool else None, meta):
            if tool is not None:
                _refuse_undeclared(tool, arguments)
            # An unknown tool name falls through to the SDK's own error.
            return await super().call_tool(name, arguments, context)


def _refuse_undeclared(tool: Tool, arguments: dict[str, Any]) -> None:
    declared = sorted(tool.input_schema.get("properties", {}))
    undeclared = sorted(set(arguments) - set(declared))
    if undeclared:
        raise ToolError(
            f"{tool.name} has no argument {', '.join(repr(name) for name in undeclared)}; "
            f"its arguments: {', '.join(declared) or 'none'}"
        )
