"""Claude as the On-call agent's model, through the Anthropic SDK."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anthropic
from anthropic.types import (
    Message,
    MessageParam,
    TextBlockParam,
    ToolParam,
    ToolResultBlockParam,
    Usage,
)

from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import ModelTurn, ToolReply, ToolRequest, ToolSpec
from ops_desk.oncall.records import TokenUsage

API_KEY_VARIABLE = "ANTHROPIC_API_KEY"

# Room for one turn's thinking plus the Finding, and low enough that the SDK
# allows it without streaming.
MAX_OUTPUT_TOKENS = 16_000


def api_key_from(environment: Mapping[str, str]) -> str:
    """Read the API key. No error message here ever contains it."""
    key = environment.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise CannotInvestigateError(
            f"{API_KEY_VARIABLE} is not set; the On-call agent needs it to call its model"
        )
    if not (key.isascii() and key.isprintable()):
        # It can't be sent as a header, and the HTTP library's error would
        # quote part of it.
        raise CannotInvestigateError(f"{API_KEY_VARIABLE} contains characters no API key has")
    return key


class ClaudeModel:
    def __init__(
        self,
        name: str,
        api_key: str,
        http_client: anthropic.DefaultAsyncHttpxClient | None = None,
    ) -> None:
        self._name = name
        self._client = anthropic.AsyncAnthropic(api_key=api_key, http_client=http_client)

    @property
    def name(self) -> str:
        return self._name

    def start(
        self, *, system: str, tools: Sequence[ToolSpec], answer_schema: dict[str, Any]
    ) -> ClaudeConversation:
        return ClaudeConversation(self._client, self._name, system, tools, answer_schema)


class ClaudeConversation:
    """One conversation. Its history is only ever added to.

    `system`, the tools and the answer schema stay the same on every request.
    That keeps the prompt cache warm and earlier thinking blocks valid.
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        answer_schema: dict[str, Any],
    ) -> None:
        self._client = client
        self._model = model
        self._system = system
        self._tools: list[ToolParam] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in tools
        ]
        self._answer_schema = answer_schema
        self._messages: list[MessageParam] = []

    async def send(
        self,
        *,
        tool_replies: Sequence[ToolReply] = (),
        text: str | None = None,
        may_call_tools: bool = True,
    ) -> ModelTurn:
        # The API wants every tool result in one message, before any text.
        content: list[ToolResultBlockParam | TextBlockParam] = [
            {
                "type": "tool_result",
                "tool_use_id": reply.request_id,
                "content": reply.text,
                "is_error": reply.is_error,
            }
            for reply in tool_replies
        ]
        if text is not None:
            content.append({"type": "text", "text": text})
        self._messages.append({"role": "user", "content": content})
        response = await self._request(may_call_tools)
        # The whole content, not just the text: thinking blocks must go back
        # exactly as they came.
        self._messages.append({"role": "assistant", "content": response.content})
        return _turn_from(response)

    async def _request(self, may_call_tools: bool) -> Message:
        try:
            return await self._client.messages.create(
                model=self._model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=self._system,
                tools=self._tools,
                # "none" rather than an empty tool list, which would change the
                # start of the prompt. Newer models refuse a forced tool call,
                # so the Finding comes from the output format, not from a tool.
                tool_choice={"type": "auto"} if may_call_tools else {"type": "none"},
                output_config={"format": {"type": "json_schema", "schema": self._answer_schema}},
                # Caches up to the newest message, so each turn re-reads the
                # ones before it at the cache price.
                cache_control={"type": "ephemeral"},
                messages=self._messages,
            )
        except anthropic.AuthenticationError as error:
            raise InvestigationStoppedError(
                f"Anthropic rejected the API key in {API_KEY_VARIABLE}"
            ) from error
        except anthropic.NotFoundError as error:
            raise InvestigationStoppedError(
                f"Anthropic has no model '{self._model}' for this API key"
            ) from error
        except anthropic.RateLimitError as error:
            raise InvestigationStoppedError(
                "Anthropic's rate limit was still in force after retrying"
            ) from error
        except anthropic.APIStatusError as error:
            raise InvestigationStoppedError(
                f"the model API answered {error.status_code}: {error.message}"
            ) from error
        except anthropic.APIConnectionError as error:
            raise InvestigationStoppedError("couldn't reach the model API") from error
        except anthropic.APIError as error:
            raise InvestigationStoppedError(f"the model API failed: {error.message}") from error


def _turn_from(response: Message) -> ModelTurn:
    return ModelTurn(
        text="".join(block.text for block in response.content if block.type == "text"),
        usage=_tokens_from(response.usage),
        tool_requests=tuple(
            ToolRequest(block.id, block.name, block.input)
            for block in response.content
            if block.type == "tool_use"
        ),
        cut_short=_why_cut_short(response),
    )


def _tokens_from(usage: Usage) -> TokenUsage:
    # The API's `input_tokens` leaves out cached tokens; they are counted apart.
    return TokenUsage(
        uncached_input=usage.input_tokens,
        cache_write=usage.cache_creation_input_tokens or 0,
        cache_read=usage.cache_read_input_tokens or 0,
        output=usage.output_tokens,
    )


def _why_cut_short(response: Message) -> str | None:
    match response.stop_reason:
        case "end_turn" | "tool_use":
            return None
        case "refusal":
            details = response.stop_details
            category = details.category if details is not None else None
            return "the model refused to continue" + (
                f" (category: {category})" if category else ""
            )
        case "max_tokens":
            return f"the model's turn was cut off at {MAX_OUTPUT_TOKENS} output tokens"
        case "model_context_window_exceeded":
            return "the Investigation outgrew the model's context window"
        case other:
            return f"the model stopped early (stop reason: {other})"
