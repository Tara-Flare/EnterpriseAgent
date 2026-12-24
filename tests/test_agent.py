"""LangGraph 单轮 Agent 路由、工具执行与响应测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import AgentDependencies, run_agent
from enterpriseagent.db.client import DatabaseError
from enterpriseagent.rag.schemas import CitationRef, RAGResult
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentStatus,
    FallbackDecision,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage, ToolCall, ToolCallResponse
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    BusinessRecordNotFound,
    UserContext,
)


def make_chunk() -> Chunk:
    content = "住宿标准为 500 元。"
    return Chunk(
        chunk_id="chk_0000000000000001",
        document_id="FIN-001",
        title="差旅费用管理制度",
        content=content,
        section="二、住宿标准",
        section_index=1,
        version="2.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path="data/documents/finance/FIN-001_v2.0.md",
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )


def make_rag_result(status: str = "success") -> RAGResult:
    chunk = make_chunk()
    citations = (
        [
            CitationRef(
                label="C1",
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                section=chunk.section,
                version=chunk.version,
                source_path=chunk.source_path,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
            )
        ]
        if status == "success"
        else []
    )
    return RAGResult(
        status=status,
        question="知识问题",
        role=Role.EMPLOYEE,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        answer="知识库答案 [C1]" if status == "success" else "证据不足",
        retrieved=[chunk] if status == "success" else [],
        citations=citations,
        token_usage={"query_embedding": 3, "llm_total": 5, "rerank": 2},
        latencies_ms={"total_ms": 12.5},
        retrieval_details={"rerank_status": "success"},
        error="rag error" if status == "error" else None,
    )


class FakeLLM:
    def __init__(
        self,
        *,
        tool_calls: list[ToolCall] | None = None,
        content: str = "",
        fallback: FallbackDecision | None = None,
        native_error: Exception | None = None,
        fallback_error: Exception | None = None,
    ) -> None:
        self.tool_calls = tool_calls or []
        self.content = content
        self.fallback = fallback
        self.native_error = native_error
        self.fallback_error = fallback_error
        self.native_calls = 0
        self.fallback_calls = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        self.native_calls += 1
        if self.native_error is not None:
            raise self.native_error
        return ToolCallResponse(
            content=self.content,
            tool_calls=self.tool_calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            latency_ms=1.0,
            finish_reason="tool_calls" if self.tool_calls else "stop",
        )

    def structured_chat(self, messages, model, **kwargs):
        self.fallback_calls += 1
        if self.fallback_error is not None:
            raise self.fallback_error
        assert self.fallback is not None
        return SimpleNamespace(
            data=self.fallback,
            usage=TokenUsage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
        )


class FakeRAG:
    def __init__(self, result: RAGResult | None = None, error: Exception | None = None) -> None:
        self.result = result or make_rag_result()
        self.error = error
        self.calls = 0

    def answer(self, question, role, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def deps(llm: FakeLLM, rag: FakeRAG | None = None) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,  # type: ignore[arg-type]
        rag_pipeline=rag or FakeRAG(),  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        top_k=3,
        current_date=date(2026, 12, 16),
    )


def test_native_knowledge_route_reuses_rag_result() -> None:
    llm = FakeLLM(tool_calls=[ToolCall(id="c1", name="search_knowledge", arguments={})])
    rag = FakeRAG(make_rag_result("success"))

    result = run_agent("P5 上海住宿标准？", deps(llm, rag))

    assert result.intent == AgentIntent.KNOWLEDGE
    assert result.tool_name == ToolName.SEARCH_KNOWLEDGE
    assert result.routing_mode == "native_function_calling"
    assert result.status == AgentStatus.SUCCESS
    assert result.answer == "知识库答案 [C1]"
    assert result.citations[0].chunk_id == "chk_0000000000000001"
    assert rag.calls == 1
    assert [item["node"] for item in result.execution_trace] == [
        "route",
        "knowledge",
        "respond",
    ]
    assert result.token_usage["route_native_total"] == 5
    assert result.token_usage["llm_total"] == 5


def test_native_business_route_uses_trusted_user_and_formats_answer(monkeypatch) -> None:
    llm = FakeLLM(
        tool_calls=[
            ToolCall(id="c1", name="get_leave_balance", arguments={})
        ]
    )
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append((dependencies.user_context.employee_id, args))
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("我的年假还剩多少天？", deps(llm))

    assert result.intent == AgentIntent.BUSINESS
    assert result.tool_name == ToolName.GET_LEAVE_BALANCE
    assert result.status == AgentStatus.SUCCESS
    assert "剩余 10 天" in result.answer
    assert result.tool_result["employee_id"] == "E0002"
    assert seen == [("E0002", {})]
    assert [item["node"] for item in result.execution_trace] == [
        "route",
        "business",
        "respond",
    ]


def test_missing_approval_expense_id_requests_clarification(monkeypatch) -> None:
    llm = FakeLLM(
        tool_calls=[
            ToolCall(id="c1", name="get_approval_status", arguments={})
        ]
    )
    called = False

    def fake_execute(dependencies, tool_name, args):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("我的报销审批结果是什么？", deps(llm))

    assert result.intent == AgentIntent.CLARIFICATION
    assert result.status == AgentStatus.CLARIFICATION_REQUIRED
    assert "报销编号" in result.answer
    assert called is False


def test_multiple_tool_calls_are_unsupported() -> None:
    llm = FakeLLM(
        tool_calls=[
            ToolCall(id="c1", name="search_knowledge", arguments={}),
            ToolCall(id="c2", name="get_leave_balance", arguments={}),
        ]
    )
    rag = FakeRAG()

    result = run_agent("查制度并查年假", deps(llm, rag))

    assert result.intent == AgentIntent.UNSUPPORTED
    assert result.status == AgentStatus.UNSUPPORTED
    assert "多工具" in result.answer
    assert rag.calls == 0


def test_unknown_tool_name_is_unsupported() -> None:
    llm = FakeLLM(
        tool_calls=[ToolCall(id="c1", name="delete_employee", arguments={})]
    )
    result = run_agent("删除员工", deps(llm))

    assert result.status == AgentStatus.UNSUPPORTED
    assert result.tool_name is None


@pytest.mark.parametrize(
    "intent, message, expected_status",
    [
        ("direct", "你好，我可以查询制度和业务数据。", AgentStatus.SUCCESS),
        ("clarification", "请提供员工编号。", AgentStatus.CLARIFICATION_REQUIRED),
        ("unsupported", "当前不支持修改审批状态。", AgentStatus.UNSUPPORTED),
    ],
)
def test_no_tool_uses_structured_fallback(
    intent: str,
    message: str,
    expected_status: AgentStatus,
) -> None:
    llm = FakeLLM(
        content="未选择工具",
        fallback=FallbackDecision(intent=intent, message=message),
    )
    result = run_agent("测试问题", deps(llm))

    assert result.intent == AgentIntent(intent)
    assert result.status == expected_status
    assert result.answer == message
    assert result.routing_mode == "structured_fallback"
    assert llm.fallback_calls == 1


def test_knowledge_insufficient_evidence_is_preserved() -> None:
    llm = FakeLLM(tool_calls=[ToolCall(id="c1", name="search_knowledge", arguments={})])
    rag = FakeRAG(make_rag_result("insufficient_evidence"))
    result = run_agent("无法回答的问题", deps(llm, rag))

    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.answer == "证据不足"
    assert result.citations == []


def test_knowledge_error_is_not_insufficient() -> None:
    llm = FakeLLM(tool_calls=[ToolCall(id="c1", name="search_knowledge", arguments={})])
    rag = FakeRAG(make_rag_result("error"))
    result = run_agent("知识问题", deps(llm, rag))

    assert result.status == AgentStatus.ERROR
    assert result.error == "rag error"


def test_business_permission_denied(monkeypatch) -> None:
    llm = FakeLLM(
        tool_calls=[
            ToolCall(
                id="c1",
                name="get_leave_balance",
                arguments={"employee_id": "E0001"},
            )
        ]
    )
    calls = 0

    def fake_execute(dependencies, tool_name, args):
        nonlocal calls
        calls += 1
        raise BusinessPermissionError("当前用户无权访问该员工数据")

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("查询 E0001 年假", deps(llm))

    assert result.status == AgentStatus.PERMISSION_DENIED
    assert "无权访问" in result.answer
    assert calls == 1


def test_business_not_found(monkeypatch) -> None:
    llm = FakeLLM(
        tool_calls=[
            ToolCall(id="c1", name="get_leave_balance", arguments={"employee_id": "E9999"})
        ]
    )

    def fake_execute(dependencies, tool_name, args):
        raise BusinessRecordNotFound("员工不存在：E9999")

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("查询 E9999 年假", deps(llm))

    assert result.status == AgentStatus.NOT_FOUND
    assert "E9999" in result.answer


def test_business_database_error(monkeypatch) -> None:
    llm = FakeLLM(
        tool_calls=[ToolCall(id="c1", name="get_leave_balance", arguments={})]
    )

    def fake_execute(dependencies, tool_name, args):
        raise DatabaseError("database unavailable")

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("查询年假", deps(llm))

    assert result.status == AgentStatus.ERROR
    assert result.error == "database unavailable"


def test_route_failure_is_distinct_from_unsupported() -> None:
    llm = FakeLLM(native_error=RuntimeError("router unavailable"))
    rag = FakeRAG()
    result = run_agent("你好", deps(llm, rag))

    assert result.status == AgentStatus.ERROR
    assert "router unavailable" in (result.error or "")
    assert rag.calls == 0


def _leave_balance_llm(**arguments: Any) -> FakeLLM:
    return FakeLLM(
        tool_calls=[
            ToolCall(id="c1", name="get_leave_balance", arguments=arguments)
        ]
    )


def test_unspecified_year_ignores_model_guess(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append(args)
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent("我的年假还剩多少天？", deps(_leave_balance_llm(year=2025)))

    assert result.status == AgentStatus.SUCCESS
    assert seen == [{}]
    assert "剩余 10 天" in result.answer


def test_explicit_year_overrides_model_year(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append(args)
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent(
        "我 2026 年的年假还剩多少天？",
        deps(_leave_balance_llm(year=2025)),
    )

    assert result.status == AgentStatus.SUCCESS
    assert seen == [{"year": 2026}]


def test_explicit_missing_history_year_returns_not_found(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append(args)
        raise BusinessRecordNotFound("年假余额不存在")

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent(
        "我 2025 年的年假还剩多少天？",
        deps(_leave_balance_llm(year=2026)),
    )

    assert result.status == AgentStatus.NOT_FOUND
    assert seen == [{"year": 2025}]


@pytest.mark.parametrize(
    "question, expected_year",
    [
        ("我今年的年假还剩多少天？", 2026),
        ("我去年的年假还剩多少天？", 2025),
    ],
)
def test_relative_year_expression(monkeypatch, question: str, expected_year: int) -> None:
    seen: list[dict[str, Any]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append(args)
        if expected_year != 2026:
            raise BusinessRecordNotFound("年假余额不存在")
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent(question, deps(_leave_balance_llm()))

    assert result.status in {AgentStatus.SUCCESS, AgentStatus.NOT_FOUND}
    assert seen == [{"year": expected_year}]


def test_ambiguous_years_require_clarification(monkeypatch) -> None:
    called = False

    def fake_execute(dependencies, tool_name, args):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr("enterpriseagent.agent.nodes._execute_business_tool", fake_execute)
    result = run_agent(
        "我 2025 年和 2026 年的年假分别是多少？",
        deps(_leave_balance_llm(year=2026)),
    )

    assert result.status == AgentStatus.CLARIFICATION_REQUIRED
    assert "哪一年" in result.answer
    assert called is False
