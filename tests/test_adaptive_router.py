"""Adaptive Router 结构化决策与输入隔离测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    AdaptiveRouter,
    RouteName,
    build_adaptive_route_messages,
)
from enterpriseagent.schemas.llm import ChatMessage, ChatRole, TokenUsage
from enterpriseagent.tools.business import DepartmentId, Role, UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


class FakeRouterLLM:
    def __init__(
        self,
        decision: AdaptiveRouteDecision | dict | None = None,
        *,
        error: Exception | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        self.decision = decision
        self.error = error
        self.usage = usage or TokenUsage(
            prompt_tokens=7,
            completion_tokens=2,
            total_tokens=9,
        )
        self.messages = None
        self.calls = 0

    def structured_chat(self, messages, response_model, **kwargs):
        self.calls += 1
        self.messages = messages
        if self.error is not None:
            raise self.error
        return SimpleNamespace(data=self.decision, usage=self.usage)


@pytest.mark.parametrize(
    "route",
    [RouteName.KNOWLEDGE, RouteName.SINGLE, RouteName.AGENTIC],
)
def test_router_uses_structured_decision_and_records_usage(route: RouteName) -> None:
    decision = AdaptiveRouteDecision(route=route, reason="测试路由理由")
    llm = FakeRouterLLM(decision)
    outcome = AdaptiveRouter(llm).classify(question="用户真实问题", user=USER)

    assert outcome.decision.route == route
    assert outcome.decision.reason == "测试路由理由"
    assert outcome.usage is not None
    assert outcome.usage.total_tokens == 9
    assert outcome.calls == 1
    assert outcome.latency_ms >= 0.0
    assert outcome.fallback is False
    assert outcome.error is None
    assert llm.calls == 1


def test_router_prompt_contains_only_question_identity_and_history() -> None:
    decision = AdaptiveRouteDecision(route=RouteName.KNOWLEDGE, reason="纯制度问答")
    llm = FakeRouterLLM(decision)
    history = [
        ChatMessage(role=ChatRole.USER, content="上一轮真实问题"),
        ChatMessage(role=ChatRole.ASSISTANT, content="上一轮真实回答 [C1]"),
    ]
    AdaptiveRouter(llm).classify(
        question="当前真实问题",
        user=USER,
        history=history,
    )
    contents = "\n".join(
        message.content if isinstance(message, ChatMessage) else message["content"]
        for message in llm.messages
    )
    assert "当前真实问题" in contents
    assert "employee_id=E0002" in contents
    assert "role=employee" in contents
    assert "department=hr" in contents
    assert "上一轮真实问题" in contents
    assert "上一轮真实回答" in contents
    for forbidden in (
        "reference_answer",
        "answer_keypoints",
        "expected_statuses",
        "required_evidence",
        "required_tool_calls",
        "sample_id",
        "question_type",
    ):
        assert forbidden not in contents


def test_router_decision_schema_is_strict() -> None:
    with pytest.raises(ValidationError):
        AdaptiveRouteDecision(
            route="knowledge",
            reason="x",
            sample_id="EV-0001",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        AdaptiveRouteDecision(route="other", reason="x")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AdaptiveRouteDecision(route=RouteName.KNOWLEDGE, reason="")


@pytest.mark.parametrize(
    "llm",
    [
        FakeRouterLLM(error=RuntimeError("router unavailable")),
        FakeRouterLLM({"route": "invalid", "reason": "非法输出"}),
    ],
)
def test_router_failure_or_invalid_output_falls_back_to_agentic(llm) -> None:
    outcome = AdaptiveRouter(llm).classify(question="问题", user=USER)

    assert outcome.decision.route == RouteName.AGENTIC
    assert outcome.fallback is True
    assert outcome.calls == 1
    assert outcome.usage is None
    assert outcome.error
    assert "保守" in outcome.decision.reason


def test_build_route_messages_does_not_invent_history() -> None:
    messages = build_adaptive_route_messages(question="问题", user=USER)
    user_message = messages[1]
    assert isinstance(user_message, ChatMessage)
    assert "已校验会话历史：\n无" in user_message.content
