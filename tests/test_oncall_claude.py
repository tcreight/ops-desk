"""The real Anthropic adapter, with its HTTP requests answered by the test."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from ops_desk.oncall.claude import ClaudeModel, api_key_from
from ops_desk.oncall.errors import CannotInvestigateError, InvestigationStoppedError
from ops_desk.oncall.model import ModelConversation, ToolReply, ToolSpec
from ops_desk.oncall.records import TokenUsage

pytestmark = pytest.mark.anyio

FAKE_KEY = "not-a-real-key"
SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
THINKING = {"type": "thinking", "thinking": "", "signature": "signed"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "get_host", "input": {"name": "pve-1"}}


def message(
    *content: dict[str, Any], stop_reason: str = "end_turn", **extra: Any
) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 5,
            "cache_creation_input_tokens": 70,
            "cache_read_input_tokens": 900,
            "output_tokens": 40,
        },
        **extra,
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def client_answering(
    handler: Callable[[httpx2.Request], httpx2.Response],
) -> anthropic.DefaultAsyncHttpxClient:
    return anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))


class Api:
    """Answers each request with the next message and keeps what was sent."""

    def __init__(self, *messages: dict[str, Any]) -> None:
        self._messages = list(messages)
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, json=self._messages.pop(0))

    def start(self) -> ModelConversation:
        return ClaudeModel("claude-sonnet-5-5", FAKE_KEY, client_answering(self.handle)).start(
            system="the prompt",
            tools=[ToolSpec("get_host", "Get one host.", SCHEMA)],
            output_schema=SCHEMA,
        )


async def test_the_request_carries_the_prompt_tools_and_output_schema() -> None:
    api = Api(message(text("{}")))
    await api.start().send(text="investigate")
    (request,) = api.requests
    assert request["model"] == "claude-sonnet-5-5"
    assert request["system"] == "the prompt"
    assert request["tools"] == [
        {"name": "get_host", "description": "Get one host.", "input_schema": SCHEMA}
    ]
    assert request["tool_choice"] == {"type": "auto"}
    assert request["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "investigate"}]}
    ]


async def test_a_response_becomes_a_turn_with_every_kind_of_token() -> None:
    second = {**TOOL_USE, "id": "toolu_2"}
    api = Api(message(THINKING, text("Looking."), TOOL_USE, second, stop_reason="tool_use"))
    turn = await api.start().send(text="investigate")
    assert turn.text == "Looking."
    assert [(r.id, r.name, r.arguments) for r in turn.tool_requests] == [
        ("toolu_1", "get_host", {"name": "pve-1"}),
        ("toolu_2", "get_host", {"name": "pve-1"}),
    ]
    assert turn.usage == TokenUsage(uncached_input=5, cache_write=70, cache_read=900, output=40)
    assert turn.cut_short is None


async def test_the_history_goes_back_unchanged_with_tool_results_first() -> None:
    api = Api(message(THINKING, TOOL_USE, stop_reason="tool_use"), message(text("{}")))
    conversation = api.start()
    await conversation.send(text="investigate")
    await conversation.send(
        tool_replies=[ToolReply("toolu_1", "no such host", is_error=True)],
        text="stop now",
        may_call_tools=False,
    )
    first, second = api.requests
    # Thinking blocks are only valid if nothing before them changes, which
    # includes the tools: they stay, and tool_choice turns them off.
    assert second["tools"] == first["tools"]
    assert second["system"] == first["system"]
    assert second["output_config"] == first["output_config"]
    assert second["tool_choice"] == {"type": "none"}
    assert second["messages"][0] == first["messages"][0]
    assert second["messages"][1] == {"role": "assistant", "content": [THINKING, TOOL_USE]}
    assert second["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "no such host",
            "is_error": True,
        },
        {"type": "text", "text": "stop now"},
    ]


@pytest.mark.parametrize(
    ("stop_reason", "extra", "expected"),
    [
        (
            "refusal",
            {"stop_details": {"type": "refusal", "category": "cyber", "explanation": None}},
            "the model refused to continue (category: cyber)",
        ),
        ("refusal", {}, "the model refused to continue"),
        ("max_tokens", {}, "the model's turn was cut off at 16000 output tokens"),
        (
            "model_context_window_exceeded",
            {},
            "the Investigation outgrew the model's context window",
        ),
        ("pause_turn", {}, "the model stopped early (stop reason: pause_turn)"),
        ("a_future_reason", {}, "the model stopped early (stop reason: a_future_reason)"),
    ],
)
async def test_an_early_stop_is_explained(
    stop_reason: str, extra: dict[str, Any], expected: str
) -> None:
    turn = await Api(message(stop_reason=stop_reason, **extra)).start().send(text="investigate")
    assert turn.cut_short == expected


async def test_the_finding_is_read_from_the_last_text_block() -> None:
    turn = await Api(message(text("Done."), text('{"a": 1}'))).start().send(text="investigate")
    assert turn.text == '{"a": 1}'


@pytest.mark.parametrize(
    ("category", "output", "billed"),
    [
        ("cyber", [], False),
        ("cryptanalysis", [], False),
        ("general_harms", [], False),
        (None, [], False),
        ("bio", [], True),
        ("frontier_llm", [], True),
        ("reasoning_extraction", [], True),
        ("a_future_category", [], True),
        # Once there is output, every category is billed.
        ("cyber", [text("Looking")], True),
        (None, [text("Looking")], True),
    ],
)
async def test_only_some_refusals_are_billed(
    category: str | None, output: list[dict[str, Any]], billed: bool
) -> None:
    details = {"type": "refusal", "category": category, "explanation": None}
    api = Api(message(*output, stop_reason="refusal", stop_details=details))
    assert (await api.start().send(text="investigate")).billed is billed


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, html="<html>Sign in to the network</html>"),
        httpx2.Response(200, content=b'{"id": ', headers={"content-type": "application/json"}),
        httpx2.Response(200, content=b'"\xff', headers={"content-type": "application/json"}),
        httpx2.Response(200, content=b"", headers={"content-type": "application/json"}),
        httpx2.Response(200, json={}),
        httpx2.Response(200, json=[]),
        httpx2.Response(200, json={**message(), "usage": None}),
    ],
    ids=["html", "cut-off-json", "not-utf-8", "empty", "no-fields", "a-list", "no-usage"],
)
async def test_an_unreadable_success_is_a_failure_not_a_crash(response: httpx2.Response) -> None:
    failure = await failure_from(lambda _: response)
    assert failure == "the model API sent a response the agent can't read"


async def failure_from(handler: Callable[[httpx2.Request], httpx2.Response]) -> str:
    model = ClaudeModel("claude-nope", FAKE_KEY, client_answering(handler))
    with pytest.raises(InvestigationStoppedError) as raised:
        await model.start(system="", tools=[], output_schema=SCHEMA).send(text="go")
    return str(raised.value)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "Anthropic rejected the API key in ANTHROPIC_API_KEY"),
        (404, "Anthropic has no model 'claude-nope' for this API key"),
        (400, "the model API answered 400"),
    ],
)
async def test_an_api_error_is_explained_without_the_key(status: int, expected: str) -> None:
    body = {"type": "error", "error": {"type": "some_error", "message": "a reason"}}
    failure = await failure_from(lambda _: httpx2.Response(status, json=body))
    assert expected in failure
    assert FAKE_KEY not in failure


async def test_an_unreachable_api_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    # Skip the SDK's own waits between retries.
    monkeypatch.setattr("anthropic._constants.INITIAL_RETRY_DELAY", 0)
    monkeypatch.setattr("anthropic._base_client.INITIAL_RETRY_DELAY", 0)

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    assert await failure_from(refuse) == "couldn't reach the model API"


def test_the_key_comes_from_the_environment() -> None:
    assert api_key_from({"ANTHROPIC_API_KEY": f"{FAKE_KEY}\n"}) == FAKE_KEY


@pytest.mark.parametrize("environment", [{}, {"ANTHROPIC_API_KEY": "  "}])
def test_a_missing_key_is_a_clear_error(environment: dict[str, str]) -> None:
    with pytest.raises(CannotInvestigateError, match="ANTHROPIC_API_KEY is not set"):
        api_key_from(environment)


def test_a_malformed_key_is_refused_without_repeating_it() -> None:
    with pytest.raises(CannotInvestigateError) as raised:
        api_key_from({"ANTHROPIC_API_KEY": "secret\nvalue"})
    assert "secret" not in str(raised.value)
