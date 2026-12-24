"""Adaptive Routing 执行、升级降级、会话与评估接入测试。"""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
    ChatSession,
    run_adaptive,
)
from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    AdaptiveRouter,
    RouteName,
    RouteOutcome,
)
from enterpriseagent.config import Settings
from enterpriseagent.rag.schemas import CitationRef, RAGResult
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import ChatMessage, ChatRole, TokenUsage
from enterpriseagent.tools.business import UserContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        final_top_k=5,
        rag_max_context_chars=6000,
    )


def make_chunk() -> Chunk:
    content = "住宿标准为 500 元/晚。"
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
    citations = []
    if status == "success":
        citations = [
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
    return RAGResult(
        status=status,
        question="纯制度问题",
        role=Role.EMPLOYEE,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        answer="制度答案 [C1]" if status == "success" else "无法回答",
        retrieved=[chunk] if status == "success" else [],
        citations=citations,
        token_usage={"query_embedding": 3, "llm_total": 5},
        latencies_ms={"retrieval_ms": 2.0, "total_ms": 12.0},
        retrieval_details={"rerank_status": "not_used"},
        error="rag error" if status == "error" else None,
    )


class FakeRAG:
    def __init__(self, status: str = "success") -> None:
        self.status = status
        self.settings = make_settings()
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []

    def answer(self, question, role, **kwargs):
        self.calls.append((question, role, kwargs))
        return make_rag_result(self.status)


class FakeRouter:
    def __init__(self, route: RouteName, reason: str = "测试路由") -> None:
        self.route = route
        self.reason = reason
        self.calls = 0

    def classify(self, *, question, user, history=None) -> RouteOutcome:
        self.calls += 1
        return RouteOutcome(
            decision=AdaptiveRouteDecision(route=self.route, reason=self.reason),
            usage=TokenUsage(prompt_tokens=6, completion_tokens=2, total_tokens=8),
            latency_ms=4.0,
            calls=1,
        )


def deps(rag: FakeRAG | None = None, llm: Any = None) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm or object(),  # type: ignore[arg-type]
        rag_pipeline=rag or FakeRAG(),  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=USER,
        top_k=5,
        current_date=date(2026, 12, 16),
    )


def make_agent_result(
    status: AgentStatus = AgentStatus.SUCCESS,
    *,
    answer: str = "执行答案",
    trace: list[dict[str, Any]] | None = None,
    token_usage: dict[str, int] | None = None,
    token_available: dict[str, bool] | None = None,
    latencies: dict[str, float] | None = None,
    tool_result: Any = None,
    executed_tools: int = 0,
    termination_reason: str | None = None,
    evidence_gain: dict[str, Any] | None = None,
    repeated_retrieval_count: int = 0,
    no_progress_count: int = 0,
    early_termination_triggered: bool = False,
) -> AgentResult:
    return AgentResult(
        status=status,
        question="执行问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        tool_result=tool_result,
        token_usage=token_usage or {"agent_decide_total": 10},
        token_usage_available=token_available or {"agent_decide_total": True},
        latencies_ms=latencies or {"total_ms": 20.0},
        execution_trace=trace or [],
        iterations=1,
        executed_tool_call_count=executed_tools,
        requested_tool_call_count=executed_tools,
        termination_reason=termination_reason,
        evidence_gain=evidence_gain or {},
        repeated_retrieval_count=repeated_retrieval_count,
        no_progress_count=no_progress_count,
        early_termination_triggered=early_termination_triggered,
    )


def test_knowledge_route_uses_naive_rag_and_preserves_evidence() -> None:
    rag = FakeRAG()
    router = FakeRouter(RouteName.KNOWLEDGE, "纯制度问答")
    single_calls = []
    agentic_calls = []
    result = run_adaptive(
        "P5 北京住宿标准是多少？",
        deps(rag),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: single_calls.append(q) or make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q) or make_agent_result(),
    )

    assert result.status == AgentStatus.SUCCESS
    assert result.initial_route == "knowledge"
    assert result.final_path == "knowledge"
    assert result.routing_mode == "adaptive_router"
    assert result.route_reason == "纯制度问答"
    assert result.route_error is None
    assert result.route_upgrade_reason is None
    assert result.router_calls == 1
    assert result.router_latency_ms == 4.0
    assert result.citations[0].chunk_id == make_chunk().chunk_id
    assert result.knowledge_chunks[0].chunk_id == make_chunk().chunk_id
    assert result.business_evidence == []
    assert rag.calls[0][2]["mode"] == "naive"
    assert single_calls == []
    assert agentic_calls == []
    assert result.token_usage["router_total"] == 8
    assert result.token_usage["llm_total"] == 5
    assert result.token_usage["query_embedding"] == 3
    assert result.token_usage_available["router_total"] is True
    assert result.latencies_ms["router_ms"] == 4.0
    assert result.latencies_ms["total_ms"] == 16.0
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 1
    assert [entry["node"] for entry in result.execution_trace[:2]] == [
        "adaptive_route",
        "adaptive_execute",
    ]
    assert result.execution_trace[1]["path"] == "knowledge"


def test_knowledge_route_can_use_advanced_mode_from_config() -> None:
    rag = FakeRAG()
    rag.settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        adaptive_rag_mode="advanced",
    )
    result = run_adaptive(
        "知识问题",
        deps(rag),
        router=FakeRouter(RouteName.KNOWLEDGE),  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=lambda q, d, **kw: make_agent_result(),
    )
    assert result.final_path == "knowledge"
    assert rag.calls[0][2]["mode"] == "advanced"


def test_knowledge_insufficient_evidence_does_not_upgrade() -> None:
    rag = FakeRAG(status="insufficient_evidence")
    agentic_calls = []
    result = run_adaptive(
        "知识库没有的问题",
        deps(rag),
        router=FakeRouter(RouteName.KNOWLEDGE),  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q) or make_agent_result(),
    )
    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.final_path == "knowledge"
    assert result.route_upgrade_reason is None
    assert agentic_calls == []
    assert not any(
        entry.get("node") == "adaptive_upgrade" for entry in result.execution_trace
    )


def test_single_route_executes_business_tool_and_keeps_real_evidence() -> None:
    since_calls = []
    trace = [
        {
            "node": "route",
            "tool_name": "get_leave_balance",
            "arguments": {"year": 2026},
            "status": "selected_tool",
        },
        {
            "node": "business",
            "tool_name": "get_leave_balance",
            "arguments": {"year": 2026},
            "status": "success",
        },
    ]
    single_result = make_agent_result(
        answer="2026 年剩余 8 天",
        trace=trace,
        tool_result={"employee_id": "E0002", "remaining_days": 8},
        executed_tools=1,
        token_usage={"route_native_total": 5},
        token_available={},
        latencies={"route_ms": 3.0, "total_ms": 6.0},
    )
    result = run_adaptive(
        "我的 2026 年年假还剩多少天？",
        deps(),
        router=FakeRouter(RouteName.SINGLE),  # type: ignore[arg-type]
        single_runner=lambda q, d: since_calls.append(q) or single_result,
        agentic_runner=lambda q, d, **kw: make_agent_result(),
    )
    assert result.status == AgentStatus.SUCCESS
    assert result.initial_route == "single"
    assert result.final_path == "single"
    assert since_calls == ["我的 2026 年年假还剩多少天？"]
    assert result.business_evidence
    assert result.business_evidence[0]["tool_name"] == "get_leave_balance"
    assert result.business_evidence[0]["result"]["remaining_days"] == 8
    assert result.executed_tool_call_count == 1
    assert result.requested_tool_call_count == 1
    assert result.retrieval_count == 0
    assert result.token_usage["router_total"] == 8
    assert result.token_usage["route_native_total"] == 5
    assert result.latencies_ms["total_ms"] == 10.0
    assert result.route_upgrade_reason is None


def test_agentic_route_handles_complex_cross_evidence_request() -> None:
    single_calls = []
    agentic_calls = []
    agentic_result = make_agent_result(token_usage={"agent_decide_total": 12})
    result = run_adaptive(
        "结合制度和我的报销综合分析",
        deps(),
        router=FakeRouter(RouteName.AGENTIC, "多工具与多跳综合"),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_calls.append(q) or make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append((q, kw)) or agentic_result,
    )
    assert result.initial_route == "agentic"
    assert result.final_path == "agentic"
    assert single_calls == []
    assert len(agentic_calls) == 1
    assert result.route_reason == "多工具与多跳综合"
    assert result.token_usage["router_total"] == 8
    assert result.token_usage["agent_decide_total"] == 12
    assert result.execution_trace[0]["node"] == "adaptive_route"


def test_single_unsupported_without_tool_upgrades_once_to_agentic() -> None:
    single_result = make_agent_result(
        status=AgentStatus.UNSUPPORTED,
        answer="当前不支持多工具",
        trace=[{"node": "route", "status": "unsupported"}],
        token_usage={"route_native_total": 5},
        token_available={"route_native_total": True},
        latencies={"total_ms": 6.0},
        executed_tools=0,
    )
    agentic_result = make_agent_result(
        answer="升级后答案",
        trace=[{"node": "decide", "status": "tool_calls"}],
        token_usage={"agent_decide_total": 12},
        token_available={"agent_decide_total": True},
        latencies={"decide_ms": 8.0, "total_ms": 10.0},
    )
    calls = {"single": 0, "agentic": 0}
    result = run_adaptive(
        "多工具综合任务",
        deps(),
        router=FakeRouter(RouteName.SINGLE),  # type: ignore[arg-type]
        single_runner=lambda q, d: calls.__setitem__("single", calls["single"] + 1)
        or single_result,
        agentic_runner=lambda q, d, **kw: calls.__setitem__("agentic", calls["agentic"] + 1)
        or agentic_result,
    )
    assert calls == {"single": 1, "agentic": 1}
    assert result.status == AgentStatus.SUCCESS
    assert result.initial_route == "single"
    assert result.final_path == "agentic"
    assert result.route_upgrade_reason == "single_returned_unsupported_without_executed_tool"
    assert result.answer == "升级后答案"
    assert result.token_usage["router_total"] == 8
    assert result.token_usage["route_native_total"] == 5
    assert result.token_usage["agent_decide_total"] == 12
    assert result.latencies_ms["total_ms"] == 20.0
    assert result.latencies_ms["router_ms"] == 4.0
    assert any(entry.get("node") == "adaptive_upgrade" for entry in result.execution_trace)


@pytest.mark.parametrize(
    "status",
    [AgentStatus.PERMISSION_DENIED, AgentStatus.NOT_FOUND],
)
def test_single_permission_denied_and_not_found_never_upgrade(
    status: AgentStatus,
) -> None:
    agentic_calls = []
    single_result = make_agent_result(
        status=status,
        answer="失败答案",
        trace=[
            {
                "node": "business",
                "tool_name": "get_leave_balance",
                "arguments": {"employee_id": "E0094"},
                "status": status.value,
            }
        ],
        tool_result=None,
        executed_tools=1,
    )
    result = run_adaptive(
        "单步业务查询",
        deps(),
        router=FakeRouter(RouteName.SINGLE),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_result,
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q) or make_agent_result(),
    )
    assert result.status == status
    assert result.initial_route == "single"
    assert result.final_path == "single"
    assert result.route_upgrade_reason is None
    assert agentic_calls == []
    assert not any(
        entry.get("node") == "adaptive_upgrade" for entry in result.execution_trace
    )


def test_explicit_multi_tool_business_request_misrouted_to_single_upgrades() -> None:
    single_result = make_agent_result(
        answer="只查到年假余额",
        trace=[
            {
                "node": "route",
                "status": "selected_tool",
                "tool_name": "get_leave_balance",
            },
            {
                "node": "business",
                "tool_name": "get_leave_balance",
                "arguments": {"year": 2026},
                "status": "success",
            },
        ],
        tool_result={
            "employee_id": "E0002",
            "year": 2026,
            "remaining_days": 8,
        },
        executed_tools=1,
        token_usage={"route_native_total": 5},
        token_available={"route_native_total": True},
        latencies={"route_ms": 3.0, "total_ms": 6.0},
    ).model_copy(update={"iterations": 1, "tool_call_count": 1})
    agentic_result = make_agent_result(
        answer="年假余额与请假记录完整答案",
        trace=[
            {"node": "decide", "status": "tool_calls"},
            {
                "node": "execute_tools",
                "tool_name": "get_leave_balance",
                "status": "success",
            },
            {
                "node": "execute_tools",
                "tool_name": "get_leave_records",
                "status": "success",
            },
            {"node": "respond", "status": "success"},
        ],
        executed_tools=2,
        token_usage={"agent_decide_total": 12},
        token_available={"agent_decide_total": True},
        latencies={"decide_ms": 8.0, "total_ms": 10.0},
    ).model_copy(
        update={
            "iterations": 2,
            "tool_call_count": 3,
            "requested_tool_call_count": 3,
            "executed_tool_call_count": 2,
            "skipped_tool_call_count": 1,
        }
    )
    calls = {"single": 0, "agentic": 0}
    result = run_adaptive(
        "查我的2026年年假余额和请假记录。",
        deps(),
        router=FakeRouter(RouteName.SINGLE, "误路由为单工具"),  # type: ignore[arg-type]
        single_runner=lambda q, d: calls.__setitem__(
            "single", calls["single"] + 1
        )
        or single_result,
        agentic_runner=lambda q, d, **kw: calls.__setitem__(
            "agentic", calls["agentic"] + 1
        )
        or agentic_result,
    )
    assert calls == {"single": 1, "agentic": 1}
    assert result.status == AgentStatus.SUCCESS
    assert result.initial_route == "single"
    assert result.final_path == "agentic"
    assert result.answer == "年假余额与请假记录完整答案"
    assert (
        result.route_upgrade_reason
        == "single_misrouted_explicit_multi_tool_request"
    )
    assert result.router_calls == 1
    assert result.token_usage == {
        "router_prompt": 6,
        "router_completion": 2,
        "router_total": 8,
        "route_native_total": 5,
        "agent_decide_total": 12,
    }
    assert result.token_usage_available["route_native_total"] is True
    assert result.token_usage_available["agent_decide_total"] is True
    assert result.latencies_ms["router_ms"] == 4.0
    assert result.latencies_ms["total_ms"] == 20.0
    # 单工具路径与 Agentic 路径的实际执行统计合并，避免遗漏或伪造
    assert result.iterations == 3
    assert result.tool_call_count == 4
    assert result.requested_tool_call_count == 4
    assert result.executed_tool_call_count == 3
    assert result.skipped_tool_call_count == 1
    assert (
        result.requested_tool_call_count
        == result.executed_tool_call_count + result.skipped_tool_call_count
    )
    assert result.execution_trace[0]["node"] == "adaptive_route"
    assert result.execution_trace[0]["route"] == "single"
    upgrade_entry = next(
        entry
        for entry in result.execution_trace
        if entry.get("node") == "adaptive_upgrade"
    )
    assert upgrade_entry["from"] == "single"
    assert upgrade_entry["to"] == "agentic"
    assert upgrade_entry["reason"] == "single_misrouted_explicit_multi_tool_request"
    assert upgrade_entry["status"] == "success"
    execute_paths = [
        entry.get("path")
        for entry in result.execution_trace
        if entry.get("node") == "adaptive_execute"
    ]
    assert execute_paths == ["single", "agentic"]


def test_explicit_business_plus_knowledge_request_misrouted_to_single_upgrades() -> None:
    single_result = make_agent_result(
        answer="只查到报销记录",
        trace=[
            {
                "node": "business",
                "tool_name": "get_expense_claims",
                "arguments": {},
                "status": "success",
            }
        ],
        tool_result=[{"expense_id": "EXP-0011"}],
        executed_tools=1,
        token_usage={"route_native_total": 5},
        token_available={"route_native_total": True},
        latencies={"total_ms": 6.0},
    ).model_copy(update={"iterations": 1, "tool_call_count": 1})
    agentic_result = make_agent_result(
        answer="结合制度与报销记录的完整判断",
        trace=[
            {
                "node": "execute_tools",
                "tool_name": "search_knowledge",
                "status": "success",
            },
            {
                "node": "execute_tools",
                "tool_name": "get_expense_claims",
                "status": "success",
            }
        ],
        executed_tools=2,
        token_usage={"agent_decide_total": 14},
        token_available={"agent_decide_total": True},
        latencies={"total_ms": 12.0},
    ).model_copy(
        update={
            "iterations": 2,
            "tool_call_count": 2,
            "requested_tool_call_count": 2,
            "executed_tool_call_count": 2,
            "retrieval_count": 1,
            "requested_retrieval_count": 1,
        }
    )
    agentic_calls: list[str] = []
    result = run_adaptive(
        "结合制度标准和我的2026年报销记录，判断住宿是否超标。",
        deps(),
        router=FakeRouter(RouteName.SINGLE, "误路由为单工具"),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_result,
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q)
        or agentic_result,
    )
    assert agentic_calls == ["结合制度标准和我的2026年报销记录，判断住宿是否超标。"]
    assert result.initial_route == "single"
    assert result.final_path == "agentic"
    assert (
        result.route_upgrade_reason
        == "single_misrouted_explicit_multi_tool_request"
    )
    assert result.answer == "结合制度与报销记录的完整判断"
    assert result.token_usage["route_native_total"] == 5
    assert result.token_usage["agent_decide_total"] == 14
    assert result.token_usage["router_total"] == 8
    assert result.router_calls == 1
    assert result.requested_tool_call_count == 3
    assert result.executed_tool_call_count == 3
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 1


@pytest.mark.parametrize(
    "status",
    [
        AgentStatus.PERMISSION_DENIED,
        AgentStatus.NOT_FOUND,
        AgentStatus.CLARIFICATION_REQUIRED,
        AgentStatus.ERROR,
    ],
)
def test_explicit_multi_tool_request_non_success_single_is_not_upgraded(
    status: AgentStatus,
) -> None:
    single_result = make_agent_result(
        status=status,
        answer="单工具失败结果",
        trace=[
            {
                "node": "business",
                "tool_name": "get_leave_balance",
                "arguments": {"year": 2026},
                "status": status.value,
            }
        ],
        tool_result=None,
        executed_tools=1,
    ).model_copy(update={"iterations": 1, "tool_call_count": 1})
    agentic_calls: list[str] = []
    result = run_adaptive(
        "查我的2026年年假余额和请假记录。",
        deps(),
        router=FakeRouter(RouteName.SINGLE, "误路由为单工具"),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_result,
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q)
        or make_agent_result(),
    )
    assert result.status == status
    assert result.initial_route == "single"
    assert result.final_path == "single"
    assert result.route_upgrade_reason is None
    assert agentic_calls == []
    assert not any(
        entry.get("node") == "adaptive_upgrade"
        for entry in result.execution_trace
    )


def test_ambiguous_tool_requirement_does_not_trigger_multi_tool_upgrade() -> None:
    single_result = make_agent_result(
        answer="请提供需要查询的报销编号",
        trace=[{"node": "route", "status": "no_tool_call"}],
        executed_tools=0,
        token_usage={"route_native_total": 5},
        token_available={"route_native_total": True},
        latencies={"total_ms": 4.0},
    ).model_copy(update={"iterations": 1})
    agentic_calls: list[str] = []
    result = run_adaptive(
        "我的报销审批结果是什么？",
        deps(),
        router=FakeRouter(RouteName.SINGLE),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_result,
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q)
        or make_agent_result(),
    )
    assert result.status == AgentStatus.SUCCESS
    assert result.final_path == "single"
    assert result.route_upgrade_reason is None
    assert agentic_calls == []


class RaisingAdaptiveLLM:
    def structured_chat(self, messages, response_model, **kwargs):
        raise RuntimeError("structured output failed")


def test_router_classification_error_is_recorded_and_falls_back_to_agentic() -> None:
    agentic_calls = []
    result = run_adaptive(
        "复杂问题",
        deps(llm=RaisingAdaptiveLLM()),
        router=AdaptiveRouter(RaisingAdaptiveLLM()),  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append(q)
        or make_agent_result(answer="Agentic 兜底答案"),
    )
    assert result.initial_route == "agentic"
    assert result.final_path == "agentic"
    assert result.route_error is not None
    assert "RuntimeError" in result.route_error
    assert result.router_calls == 1
    assert result.router_latency_ms >= 0.0
    assert result.token_usage_available["router_total"] is False
    assert "router_total" not in result.token_usage
    assert agentic_calls == ["复杂问题"]
    route_trace = result.execution_trace[0]
    assert route_trace["node"] == "adaptive_route"
    assert route_trace["status"] == "fallback"
    assert "error" in route_trace


def test_existing_history_is_routed_to_agentic_without_router_call() -> None:
    router = FakeRouter(RouteName.KNOWLEDGE)
    agentic_calls = []
    history = [
        ChatMessage(role=ChatRole.USER, content="第一轮真实提问"),
        ChatMessage(role=ChatRole.ASSISTANT, content="第一轮真实回答"),
    ]
    result = run_adaptive(
        "那第二年呢？",
        deps(),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append((q, kw))
        or make_agent_result(answer="继承历史答案"),
    )
    # history 参数缺失时按首轮处理；下面传入 history 验证保守路由
    _ = result
    assert router.calls == 1

    router2 = FakeRouter(RouteName.KNOWLEDGE)
    result2 = run_adaptive(
        "那第二年呢？",
        deps(),
        history=history,
        router=router2,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=lambda q, d, **kw: agentic_calls.append((q, kw))
        or make_agent_result(answer="继承历史答案"),
    )
    assert router2.calls == 0
    assert result2.initial_route == "agentic"
    assert result2.final_path == "agentic"
    assert result2.router_calls == 0
    assert "会话历史" in (result2.route_reason or "")
    assert agentic_calls[-1][0] == "那第二年呢？"
    assert agentic_calls[-1][1]["history"] == history
    assert result2.route_upgrade_reason is None


class FakeSessionDB:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        row = self.rows.get(str(params[0]))
        return {"status": "active", **row} if row else None


def test_adaptive_chat_session_preserves_history_and_isolates_users() -> None:
    rows = {
        "E0002": {"employee_id": "E0002", "role": "employee", "department": "hr"},
        "E0011": {"employee_id": "E0011", "role": "manager", "department": "finance"},
    }
    db = FakeSessionDB(rows)
    router = FakeRouter(RouteName.KNOWLEDGE)
    agentic_history_seen: list[Any] = []

    def agentic_runner(question, dependencies, **kwargs):
        agentic_history_seen.append(kwargs.get("history"))
        return make_agent_result(
            answer="基于历史回答",
            token_usage={"agent_decide_total": 11},
            token_available={"agent_decide_total": True},
        )

    first = AdaptiveChatSession(
        AgentDependencies(
            llm_client=object(),  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=db,  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 16),
        ),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=agentic_runner,
    )
    second = AdaptiveChatSession(
        AgentDependencies(
            llm_client=object(),  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=db,  # type: ignore[arg-type]
            user_context=UserContext(
                employee_id="E0011",
                role=Role.MANAGER,
                department=DepartmentId.FINANCE,
            ),
            top_k=5,
            current_date=date(2026, 12, 16),
        ),
        router=router,  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=agentic_runner,
    )

    turn1 = first.ask("北京住宿标准是多少？")
    assert turn1.initial_route == "knowledge"
    assert first.history[0].content == "北京住宿标准是多少？"
    assert first.history[1].content == turn1.answer
    assert second.history == []
    assert second.business_evidence == []
    assert turn1.session_token_usage["router_total"] == 8
    assert turn1.session_token_usage["llm_total"] == 5

    turn2 = first.ask("那上海呢？")
    assert turn2.initial_route == "agentic"
    assert turn2.final_path == "agentic"
    assert turn2.router_calls == 0
    assert agentic_history_seen[-1][0].content == "北京住宿标准是多少？"
    assert turn2.session_token_usage["router_total"] == 8
    assert turn2.session_token_usage["llm_total"] == 5
    assert turn2.session_token_usage["agent_decide_total"] == 11
    assert second.history == []


def test_default_chat_session_remains_agentic_compatible(monkeypatch) -> None:
    calls = []

    def fake_agentic(question, dependencies, *, history=None, prior_business_evidence=None):
        calls.append((question, list(history or [])))
        return make_agent_result(answer="原会话结果")

    monkeypatch.setattr("enterpriseagent.agent.session.run_agentic", fake_agentic)
    session = ChatSession(
        AgentDependencies(
            llm_client=object(),  # type: ignore[arg-type]
            rag_pipeline=FakeRAG(),  # type: ignore[arg-type]
            db_client=FakeSessionDB(
                {
                    "E0002": {
                        "employee_id": "E0002",
                        "role": "employee",
                        "department": "hr",
                    }
                }
            ),  # type: ignore[arg-type]
            user_context=USER,
        )
    )
    result = session.ask("默认会话问题")
    assert result.answer == "原会话结果"
    assert calls[0][0] == "默认会话问题"
    assert calls[0][1] == []




def test_run_agent_cli_accepts_adaptive_mode_and_runs_once(monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_agent_script",
        PROJECT_ROOT / "scripts" / "run_agent.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)

    args = module.parse_args(
        [
            "北京住宿标准？",
            "--employee-id",
            "E0002",
            "--mode",
            "adaptive",
            "--adaptive-rag-mode",
            "advanced",
        ]
    )
    assert args.mode == "adaptive"
    assert args.adaptive_rag_mode == "advanced"
    interactive = module.parse_args(
        ["--employee-id", "E0002", "--mode", "adaptive", "--interactive"]
    )
    assert interactive.interactive is True

    captured = []

    def fake_adaptive(
        question,
        dependencies,
        *,
        knowledge_mode="naive",
        enable_evidence_termination=False,
        enable_evidence_verifier=False,
    ):
        captured.append((question, knowledge_mode))
        return make_agent_result(answer="Adaptive CLI 答案")

    monkeypatch.setattr(module, "run_adaptive", fake_adaptive)
    lazy = SimpleNamespace(take_init_ms=lambda: 3.0)
    result = module.run_once(
        "北京住宿标准？",
        mode="adaptive",
        deps=deps(),
        lazy_rag=lazy,  # type: ignore[arg-type]
        adaptive_knowledge_mode="advanced",
    )
    assert captured == [("北京住宿标准？", "advanced")]
    assert result.answer == "Adaptive CLI 答案"
    assert result.cold_start is True
    assert result.latencies_ms["knowledge_component_init_ms"] == 3.0


def test_single_conversion_only_uses_result_for_success_status() -> None:
    single_result = make_agent_result(
        status=AgentStatus.PERMISSION_DENIED,
        answer="当前身份无权访问",
        trace=[
            {
                "node": "business",
                "tool_name": "get_leave_balance",
                "arguments": {"employee_id": "E0094"},
                "status": "permission_denied",
            }
        ],
        tool_result={"secret_balance": 999},
        executed_tools=1,
    )
    result = run_adaptive(
        "查询 E0094 年假",
        deps(),
        router=FakeRouter(RouteName.SINGLE),  # type: ignore[arg-type]
        single_runner=lambda q, d: single_result,
        agentic_runner=lambda q, d, **kw: make_agent_result(),
    )
    assert result.status == AgentStatus.PERMISSION_DENIED
    assert result.final_path == "single"
    assert result.business_evidence[0]["status"] == "permission_denied"
    assert result.business_evidence[0]["result"] is None
    assert "secret_balance" not in str(result.business_evidence)



def test_adaptive_forwards_evidence_termination_flag_to_agentic_runner() -> None:
    seen: list[bool] = []

    def agentic_runner(question, dependencies, **kwargs):
        seen.append(dependencies.enable_evidence_termination)
        return make_agent_result(
            termination_reason="no_new_evidence",
            evidence_gain={"totals": {"new_chunks": 0}},
            repeated_retrieval_count=1,
            no_progress_count=1,
            early_termination_triggered=True,
        )

    result = run_adaptive(
        "复杂多跳问题",
        deps(),
        router=FakeRouter(RouteName.AGENTIC),  # type: ignore[arg-type]
        single_runner=lambda q, d: make_agent_result(),
        agentic_runner=agentic_runner,
        enable_evidence_termination=True,
    )
    assert seen == [True]
    assert result.final_path == "agentic"
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert result.repeated_retrieval_count == 1
    assert result.no_progress_count == 1
    assert result.evidence_gain["totals"]["new_chunks"] == 0
