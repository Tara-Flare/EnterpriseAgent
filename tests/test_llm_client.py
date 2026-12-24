"""统一 LLM 客户端测试。"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from enterpriseagent.config import Settings
from enterpriseagent.llm import (
    LLMAPIError,
    LLMClient,
    LLMConfigurationError,
    LLMConnectionError,
    LLMResponseError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMTruncatedResponseError,
)
from enterpriseagent.schemas.llm import ChatMessage, ChatRole, ToolCall


class FakeCompletions:
    """模拟 OpenAI chat.completions 资源。"""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.last_request: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.last_request = kwargs
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    """模拟 OpenAI 客户端。"""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.completions = FakeCompletions(response=response, error=error)
        self.chat = SimpleNamespace(completions=self.completions)


class Answer(BaseModel):
    """结构化输出测试模型。"""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    score: int = Field(ge=0)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="sk-test-secret",
        llm_base_url="https://api.example.com/v1",
        llm_model="test-model",
        llm_temperature=0.2,
        llm_max_tokens=256,
    )


def make_response(
    content: str | None = "hello",
    *,
    model: str = "fake-model",
    usage: Any = "default",
    finish_reason: str = "stop",
    tool_calls: Any = None,
) -> SimpleNamespace:
    if usage == "default":
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
    return SimpleNamespace(
        id="resp-test",
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def http_response(status_code: int) -> httpx2.Response:
    request = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx2.Response(status_code, request=request, json={})


def test_chat_success(settings: Settings) -> None:
    fake = FakeClient(response=make_response())
    client = LLMClient(settings=settings, client=fake)

    response = client.chat(
        [
            ChatMessage(role=ChatRole.SYSTEM, content="system prompt"),
            {"role": "user", "content": "hello"},
        ]
    )

    assert response.content == "hello"
    assert response.model == "fake-model"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 5
    assert response.usage.total_tokens == 15
    assert response.usage.usage_available is True
    assert response.finish_reason == "stop"
    assert response.latency_ms >= 0

    request = fake.completions.last_request
    assert request["model"] == "test-model"
    assert request["temperature"] == 0.2
    assert request["max_tokens"] == 256
    assert request["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]
    assert "response_format" not in request


def test_chat_json_mode_override(settings: Settings) -> None:
    fake = FakeClient(response=make_response(content='{"ok": true}'))
    client = LLMClient(settings=settings, client=fake)

    client.chat([{"role": "user", "content": "json"}], json_mode=True)

    assert fake.completions.last_request["response_format"] == {
        "type": "json_object"
    }


def test_chat_json_mode_from_settings(settings: Settings) -> None:
    settings = settings.model_copy(update={"llm_json_mode": True})
    fake = FakeClient(response=make_response(content="{}"))
    client = LLMClient(settings=settings, client=fake)

    client.chat([{"role": "user", "content": "json"}])

    assert fake.completions.last_request["response_format"] == {
        "type": "json_object"
    }


def test_chat_without_usage(settings: Settings) -> None:
    fake = FakeClient(response=make_response(usage=None))
    client = LLMClient(settings=settings, client=fake)

    response = client.chat([{"role": "user", "content": "hello"}])

    assert response.usage.total_tokens == 0
    assert response.usage.usage_available is False


def test_chat_with_empty_usage_object(settings: Settings) -> None:
    fake = FakeClient(response=make_response(usage=SimpleNamespace()))
    client = LLMClient(settings=settings, client=fake)

    response = client.chat([{"role": "user", "content": "hello"}])

    assert response.usage.usage_available is False


def test_structured_chat_success(settings: Settings) -> None:
    fake = FakeClient(response=make_response(content='{"answer": "ok", "score": 5}'))
    client = LLMClient(settings=settings, client=fake)

    response = client.structured_chat(
        [{"role": "user", "content": "answer"}],
        Answer,
    )

    assert isinstance(response.data, Answer)
    assert response.data.answer == "ok"
    assert response.data.score == 5
    assert response.latency_ms >= 0

    response_format = fake.completions.last_request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "Answer"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["properties"]["answer"]


@pytest.mark.parametrize(
    "content",
    [
        'not json',
        '{"answer": "ok"}',
        '{"answer": "", "score": 5}',
        '{"answer": "ok", "score": "5"}',
    ],
)
def test_structured_chat_invalid_output(settings: Settings, content: str) -> None:
    fake = FakeClient(response=make_response(content=content))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMStructuredOutputError):
        client.structured_chat([{"role": "user", "content": "answer"}], Answer)


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_truncated_response_raises(
    settings: Settings,
    finish_reason: str,
) -> None:
    fake = FakeClient(response=make_response(finish_reason=finish_reason))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMTruncatedResponseError):
        client.chat([{"role": "user", "content": "hello"}])


def test_missing_content_raises(settings: Settings) -> None:
    fake = FakeClient(response=make_response(content=None))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMResponseError):
        client.chat([{"role": "user", "content": "hello"}])


def test_empty_choices_raises(settings: Settings) -> None:
    response = SimpleNamespace(model="fake-model", choices=[], usage=None)
    fake = FakeClient(response=response)
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMResponseError):
        client.chat([{"role": "user", "content": "hello"}])


def test_timeout_is_wrapped(settings: Settings) -> None:
    request = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    fake = FakeClient(error=openai.APITimeoutError(request=request))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMTimeoutError):
        client.chat([{"role": "user", "content": "hello"}])


def test_connection_error_is_wrapped(settings: Settings) -> None:
    request = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    fake = FakeClient(error=openai.APIConnectionError(request=request))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMConnectionError):
        client.chat([{"role": "user", "content": "hello"}])


def test_api_status_error_is_wrapped(settings: Settings) -> None:
    error = openai.APIStatusError(
        "server error",
        response=http_response(500),
        body=None,
    )
    fake = FakeClient(error=error)
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMAPIError) as exc_info:
        client.chat([{"role": "user", "content": "hello"}])

    assert exc_info.value.status_code == 500


def test_authentication_error_does_not_leak_key(settings: Settings) -> None:
    error = openai.AuthenticationError(
        "unauthorized",
        response=http_response(401),
        body=None,
    )
    fake = FakeClient(error=error)
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMConfigurationError) as exc_info:
        client.chat([{"role": "user", "content": "hello"}])

    assert "sk-test-secret" not in str(exc_info.value)


def test_empty_messages_rejected(settings: Settings) -> None:
    client = LLMClient(settings=settings, client=FakeClient())

    with pytest.raises(LLMConfigurationError):
        client.chat([])


def test_invalid_temperature_override_rejected(settings: Settings) -> None:
    client = LLMClient(settings=settings, client=FakeClient())

    with pytest.raises(LLMConfigurationError):
        client.chat([{"role": "user", "content": "hello"}], temperature=3.0)


def test_client_uses_settings_for_timeout_and_retries(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_openai(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr("enterpriseagent.llm.client.OpenAI", fake_openai)
    LLMClient(settings=settings)

    assert captured["api_key"] == "sk-test-secret"
    assert captured["base_url"] == settings.llm_base_url
    assert captured["timeout"] == settings.llm_timeout
    assert captured["max_retries"] == settings.llm_max_retries


def test_logs_do_not_contain_secret_or_prompt(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="enterpriseagent.llm.client")
    fake = FakeClient(response=make_response())
    client = LLMClient(settings=settings, client=fake)

    client.chat(
        [{"role": "user", "content": "CONFIDENTIAL_PROMPT_CONTENT"}],
        json_mode=True,
    )

    assert "sk-test-secret" not in caplog.text
    assert "CONFIDENTIAL_PROMPT_CONTENT" not in caplog.text
    assert "LLM 调用完成" in caplog.text


def test_structured_log_uses_total_latency(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.INFO, logger="enterpriseagent.llm.client")
    times = iter([0.0, 0.02])
    monkeypatch.setattr(
        "enterpriseagent.llm.client.perf_counter",
        lambda: next(times),
    )
    fake = FakeClient(response=make_response(content='{"answer": "ok", "score": 5}'))
    client = LLMClient(settings=settings, client=fake)

    response = client.structured_chat(
        [{"role": "user", "content": "answer"}],
        Answer,
    )

    assert response.latency_ms == 20.0
    assert "latency_ms=20.00" in caplog.text


def test_chat_with_tools_parses_tool_calls(settings: Settings) -> None:
    raw_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="get_leave_balance",
            arguments='{"employee_id": "E0002"}',
        ),
    )
    fake = FakeClient(
        response=make_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[raw_call],
        )
    )
    client = LLMClient(settings=settings, client=fake)

    result = client.chat_with_tools(
        [{"role": "user", "content": "查询年假"}],
        [
            {
                "type": "function",
                "function": {"name": "get_leave_balance", "parameters": {"type": "object"}},
            }
        ],
        temperature=0.0,
    )

    assert result.tool_calls[0].name == "get_leave_balance"
    assert result.tool_calls[0].arguments == {"employee_id": "E0002"}
    assert result.finish_reason == "tool_calls"
    assert fake.completions.last_request["tool_choice"] == "auto"
    assert fake.completions.last_request["tools"]


def test_chat_with_tools_without_tool_call(settings: Settings) -> None:
    fake = FakeClient(response=make_response(content="你好", tool_calls=None))
    client = LLMClient(settings=settings, client=fake)

    result = client.chat_with_tools(
        [{"role": "user", "content": "你好"}],
        [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
    )

    assert result.tool_calls == []
    assert result.content == "你好"


def test_chat_with_tools_rejects_invalid_arguments(settings: Settings) -> None:
    raw_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="get_leave_balance", arguments="not-json"),
    )
    fake = FakeClient(
        response=make_response(content="", finish_reason="tool_calls", tool_calls=[raw_call])
    )
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMResponseError):
        client.chat_with_tools(
            [{"role": "user", "content": "查询"}],
            [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
        )


def test_chat_message_supports_tool_protocol(settings: Settings) -> None:
    call = ToolCall(id="call-1", name="get_leave_balance", arguments={})
    assistant = ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[call])
    tool = ChatMessage(role=ChatRole.TOOL, content='{"status": "ok"}', tool_call_id="call-1")

    assert assistant.content == ""
    assert tool.tool_call_id == "call-1"

    with pytest.raises(ValidationError):
        ChatMessage(role=ChatRole.TOOL, content="result")
    with pytest.raises(ValidationError):
        ChatMessage(role=ChatRole.USER, content="x", tool_calls=[call])


def test_chat_with_tools_serializes_full_message_history(settings: Settings) -> None:
    call = ToolCall(id="call-1", name="get_leave_balance", arguments={})
    messages = [
        ChatMessage(role=ChatRole.USER, content="查询年假"),
        ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[call]),
        ChatMessage(role=ChatRole.TOOL, content='{"remaining_days": 10}', tool_call_id="call-1"),
        ChatMessage(role=ChatRole.USER, content="谢谢"),
    ]
    fake = FakeClient(response=make_response(content="不客气"))
    client = LLMClient(settings=settings, client=fake)

    result = client.chat_with_tools(
        messages,
        [{"type": "function", "function": {"name": "get_leave_balance", "parameters": {"type": "object"}}}],
    )

    assert result.content == "不客气"
    sent = fake.completions.last_request["messages"]
    assert sent[1]["role"] == "assistant"
    assert "content" not in sent[1]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert sent[2] == {
        "role": "tool",
        "content": '{"remaining_days": 10}',
        "tool_call_id": "call-1",
    }


def test_chat_with_tools_rejects_missing_tool_result(settings: Settings) -> None:
    call = ToolCall(id="call-1", name="get_leave_balance", arguments={})
    fake = FakeClient(response=make_response(content="ok"))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMConfigurationError):
        client.chat_with_tools(
            [
                ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[call]),
                ChatMessage(role=ChatRole.USER, content="继续"),
            ],
            [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
        )


def test_chat_with_tools_rejects_wrong_tool_result_id(settings: Settings) -> None:
    call = ToolCall(id="call-1", name="get_leave_balance", arguments={})
    fake = FakeClient(response=make_response(content="ok"))
    client = LLMClient(settings=settings, client=fake)

    with pytest.raises(LLMConfigurationError):
        client.chat_with_tools(
            [
                ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[call]),
                ChatMessage(role=ChatRole.TOOL, content="result", tool_call_id="call-2"),
            ],
            [{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
        )
