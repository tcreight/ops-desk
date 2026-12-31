"""Claude as the On-call agent's model, through the Anthropic SDK."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Annotated, Any, Literal, Self

import anthropic
from anthropic.types import (
    Message,
    MessageParam,
    TextBlockParam,
    ToolParam,
    ToolResultBlockParam,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    Tag,
    ValidationError,
)

from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import ModelTurn, ToolReply, ToolRequest, ToolSpec
from ops_desk.oncall.records import TokenUsage

API_KEY_VARIABLE = "ANTHROPIC_API_KEY"

# Room for one turn's thinking plus the Finding, and low enough that the SDK
# allows it without streaming.
MAX_OUTPUT_TOKENS = 16_000

_UNREADABLE = "the model API sent a response the agent can't read"

# A refusal before any output is free in these categories, None being a refusal
# without one. From
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing,
# read 2026-12-30. A category added later counts as billed until it's listed.
_UNBILLED_REFUSALS = ("cyber", "cryptanalysis", "general_harms", None)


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
    """Use it with `async with`, which closes its connections at the end.

    One model can serve any number of Investigations before that.
    """

    def __init__(
        self,
        name: str,
        api_key: str,
        http_client: anthropic.DefaultAsyncHttpxClient | None = None,
    ) -> None:
        self._name = name
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            http_client=http_client,
            # Its spans can hold whole prompts. The agent makes its own
            # (investigation_trace.py), and Anthropic has no use for their IDs.
            open_telemetry={"traces": False, "propagation": False},
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._client.close()

    @property
    def name(self) -> str:
        return self._name

    def start(
        self, *, system: str, tools: Sequence[ToolSpec], output_schema: dict[str, Any]
    ) -> ClaudeConversation:
        return ClaudeConversation(self._client, self._name, system, tools, output_schema)


class ClaudeConversation:
    """One conversation. Its history is only ever added to.

    `system`, the tools and the output schema stay the same on every request.
    That keeps the prompt cache warm and earlier thinking blocks valid.
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        output_schema: dict[str, Any],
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
        self._output_schema = output_schema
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
        turn = _turn_from(response)
        # The whole content, not just the text: thinking blocks must go back
        # exactly as they came.
        self._messages.append({"role": "assistant", "content": response.content})
        return turn

    async def _request(self, may_call_tools: bool) -> Message:
        try:
            return await self._client.messages.create(
                model=self._model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=self._system,
                tools=self._tools,
                # "none" rather than an empty tool list. Either way the history
                # is no longer read from the cache, but "none" keeps the cached
                # tools and system prompt, and keeps thinking blocks valid.
                # Newer models refuse a forced tool call, so the Finding comes
                # from the output format, not from a tool.
                tool_choice={"type": "auto"} if may_call_tools else {"type": "none"},
                output_config={"format": {"type": "json_schema", "schema": self._output_schema}},
                # Caches up to the newest message, so each turn re-reads the
                # ones before it at the cache price.
                cache_control={"type": "ephemeral"},
                messages=self._messages,
            )
        except (ValueError, RecursionError) as error:
            # A 200 whose body is broken: not JSON or not UTF-8, a number too
            # long to read, or nesting too deep. The SDK lets these through as
            # they are.
            raise InvestigationStoppedError(_UNREADABLE) from error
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


class _Read(BaseModel):
    """Base for the parts of a response the agent reads. Other fields are ignored.

    The SDK doesn't check a 200 against its types: an HTML page arrives as a
    string, a missing field as None and a wrong type as it is. So everything
    the agent uses is declared, and checked, here.
    """

    model_config = ConfigDict(from_attributes=True)


_Name = Annotated[StrictStr, Field(min_length=1)]
_Count = Annotated[StrictInt, Field(ge=0)]


class _TextBlock(_Read):
    type: Literal["text"]
    text: StrictStr


class _ToolUseBlock(_Read):
    type: Literal["tool_use"]
    id: _Name
    name: _Name
    input: dict[StrictStr, JsonValue]


class _OtherBlock(_Read):
    """Thinking, or a kind added later. It is sent back but not read."""

    type: StrictStr


def _block_kind(block: object) -> str:
    kind = getattr(block, "type", None)
    return kind if kind in ("text", "tool_use") else "other"


_Block = Annotated[
    Annotated[_TextBlock, Tag("text")]
    | Annotated[_ToolUseBlock, Tag("tool_use")]
    | Annotated[_OtherBlock, Tag("other")],
    Discriminator(_block_kind),
]


class _Usage(_Read):
    # Leaves out cached tokens; they are counted apart.
    input_tokens: _Count
    cache_creation_input_tokens: _Count | None
    cache_read_input_tokens: _Count | None
    output_tokens: _Count


class _StopDetails(_Read):
    category: StrictStr | None


class _Response(_Read):
    content: list[_Block]
    stop_reason: StrictStr | None
    stop_details: _StopDetails | None
    usage: _Usage

    @property
    def refusal_category(self) -> str | None:
        return self.stop_details.category if self.stop_details is not None else None


def _check_it_can_be_sent_back(message: Message) -> None:
    """Refuse text or numbers that parse from JSON but can't be written to it.

    Half of a surrogate pair, NaN and very deep nesting are the ones. Every block
    goes back to the API on the next request, even those the agent doesn't read,
    so one of these would crash that request. Nothing else in the message goes
    back, so nothing else is checked.
    """
    try:
        # No warnings: pydantic would print one for each block type it doesn't know.
        contents = message.model_dump(include={"content"}, exclude_unset=True, warnings=False)
        json.dumps(contents, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, RecursionError) as error:
        raise InvestigationStoppedError(_UNREADABLE) from error


def _turn_from(message: Message) -> ModelTurn:
    try:
        response = _Response.model_validate(message)
    except ValidationError as error:
        raise InvestigationStoppedError(_UNREADABLE) from error
    _check_it_can_be_sent_back(message)
    texts = [block.text for block in response.content if isinstance(block, _TextBlock)]
    asks_for_tools = any(isinstance(block, _ToolUseBlock) for block in response.content)
    # Only text blocks. Newer models put their longer notes between tool calls in
    # `thinking` blocks, which come back empty unless asked for.
    remarks = texts if asks_for_tools else texts[:-1]
    return ModelTurn(
        # Claude may write a remark before its structured output, so that is in
        # the last text block.
        text=texts[-1] if texts else "",
        remark="\n\n".join(text.strip() for text in remarks if text.strip()),
        usage=TokenUsage(
            uncached_input=response.usage.input_tokens,
            cache_write=response.usage.cache_creation_input_tokens or 0,
            cache_read=response.usage.cache_read_input_tokens or 0,
            output=response.usage.output_tokens,
        ),
        tool_requests=tuple(
            ToolRequest(block.id, block.name, block.input)
            for block in response.content
            if isinstance(block, _ToolUseBlock)
        ),
        cut_short=_why_cut_short(response),
        billed=_is_billed(response),
    )


def _is_billed(response: _Response) -> bool:
    """Whether Anthropic charges for this turn. Usage is reported either way."""
    if response.stop_reason != "refusal" or response.content:
        return True
    return response.refusal_category not in _UNBILLED_REFUSALS


def _why_cut_short(response: _Response) -> str | None:
    match response.stop_reason:
        case "end_turn" | "tool_use":
            return None
        case "refusal":
            category = response.refusal_category
            return "the model refused to continue" + (
                f" (category: {category})" if category else ""
            )
        case "max_tokens":
            return f"the model's turn was cut off at {MAX_OUTPUT_TOKENS} output tokens"
        case "model_context_window_exceeded":
            return "the Investigation outgrew the model's context window"
        case other:
            return f"the model stopped early (stop reason: {other})"
