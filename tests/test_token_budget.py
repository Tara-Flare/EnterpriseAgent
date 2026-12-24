"""P3 Token 估算、输入预算与 LLM 调用边界检查测试。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from enterpriseagent.config import Settings
from enterpriseagent.llm import LLMClient, LLMInputBudgetExceededError
from enterpriseagent.llm.token_budget import (
    TOKEN_ESTIMATE_APPROXIMATE,
    TOKEN_ESTIMATE_LIMITATION,
    budget_from_settings,
    compute_input_budget,
    estimate_messages_tokens,
    estimate_request_input_tokens,
    estimate_text_tokens,
    estimate_tool_schemas_tokens,
)
from enterpriseagent.schemas.llm import ChatMessage, ChatRole, ToolCall


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test-secret",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "llm_context_window": 1024,
        "llm_output_reserve_tokens": 800,
        "llm_input_safety_margin_tokens": 100,
        "llm_input_budget_tokens": None,
        "llm_max_tokens": None,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


class FakeCompletions:
    def __init__(self, response: Any = None) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response: Any = None) -> None:
        self.completions = FakeCompletions(response)
        self.chat = SimpleNamespace(completions=self.completions)


def make_response() -> Any:
    return SimpleNamespace(
        model="fake-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="hello", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


def test_text_messages_and_tool_schema_token_estimation() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("企业制度") == 4
    assert estimate_text_tokens("企业制度 standard") > estimate_text_tokens("企业制度")
    assert TOKEN_ESTIMATE_APPROXIMATE is True
    assert "Tokenizer" in TOKEN_ESTIMATE_LIMITATION

    messages = [
        ChatMessage(role=ChatRole.SYSTEM, content="你是企业助手"),
        ChatMessage(role=ChatRole.USER, content="查询我的年假余额"),
        ChatMessage(
            role=ChatRole.ASSISTANT,
            content="",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="get_leave_balance",
                    arguments={"year": 2026},
                )
            ],
        ),
        ChatMessage(
            role=ChatRole.TOOL,
            content='{"remaining_days":8}',
            tool_call_id="call-1",
        ),
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_leave_balance",
                "description": "查询员工年假余额",
                "parameters": {
                    "type": "object",
                    "properties": {"year": {"type": "integer"}},
                },
            },
        }
    ]
    message_tokens = estimate_messages_tokens(messages)
    assert message_tokens > estimate_messages_tokens(messages[:2])
    assert estimate_tool_schemas_tokens(tools) > 0
    assert estimate_request_input_tokens(
        messages,
        tools=tools,
        response_format={"type": "json_object"},
    ) > message_tokens
    assert estimate_messages_tokens(messages) == message_tokens


def test_input_budget_calculation_respects_reserve_margin_and_app_limit() -> None:
    budget = compute_input_budget(
        context_window=1000,
        output_reserve=200,
        safety_margin=100,
    )
    assert budget.input_budget == 700
    assert (
        compute_input_budget(
            context_window=1000,
            output_reserve=200,
            safety_margin=100,
            application_limit=500,
        ).input_budget
        == 500
    )
    assert (
        compute_input_budget(
            context_window=1000,
            output_reserve=200,
            safety_margin=100,
            application_limit=900,
        ).input_budget
        == 700
    )
    assert (
        budget_from_settings(
            make_settings(),
            requested_max_tokens=900,
        ).input_budget
        == 24
    )
    with pytest.raises(ValueError):
        compute_input_budget(
            context_window=300,
            output_reserve=200,
            safety_margin=100,
        )
    with pytest.raises(ValueError):
        compute_input_budget(
            context_window=1000,
            output_reserve=-1,
            safety_margin=0,
        )
    with pytest.raises(ValueError):
        compute_input_budget(
            context_window=1000,
            output_reserve=100,
            safety_margin=100,
            application_limit=0,
        )


def test_llm_client_rejects_over_budget_input_without_deleting_messages() -> None:
    fake = FakeClient(make_response())
    client = LLMClient(settings=make_settings(), client=fake)
    small_messages = [ChatMessage(role=ChatRole.USER, content="你好")]
    assert client.chat(small_messages).content == "hello"
    assert len(fake.completions.calls) == 1

    large_messages = [
        ChatMessage(role=ChatRole.SYSTEM, content="制度" * 80),
        ChatMessage(role=ChatRole.USER, content="查询" * 80),
    ]
    snapshot = [message.model_dump() for message in large_messages]
    with pytest.raises(LLMInputBudgetExceededError) as exc_info:
        client.chat(large_messages)
    assert exc_info.value.estimated_tokens > exc_info.value.input_budget
    assert "预算" in str(exc_info.value)
    assert [message.model_dump() for message in large_messages] == snapshot
    assert len(fake.completions.calls) == 1


def test_llm_client_tool_schema_budget_and_config_errors() -> None:
    fake = FakeClient(make_response())
    client = LLMClient(settings=make_settings(), client=fake)
    huge_tools = [
        {
            "type": "function",
            "function": {
                "name": "huge_tool",
                "description": "制度" * 200,
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with pytest.raises(LLMInputBudgetExceededError):
        client.chat_with_tools(
            [ChatMessage(role=ChatRole.USER, content="查询")],
            huge_tools,
        )
    assert fake.completions.calls == []

    invalid_settings = make_settings(
        llm_context_window=1024,
        llm_output_reserve_tokens=900,
        llm_input_safety_margin_tokens=200,
    )
    invalid_client = LLMClient(settings=invalid_settings, client=FakeClient())
    with pytest.raises(Exception) as exc_info:
        invalid_client.chat([ChatMessage(role=ChatRole.USER, content="你好")])
    assert "输入预算" in str(exc_info.value)
