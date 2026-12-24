"""Agentic RAG 有界循环、工具协议、多跳与多轮会话测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import AgentDependencies, ChatSession, run_agentic
from enterpriseagent.config import Settings
from enterpriseagent.llm import LLMClient
from enterpriseagent.llm.token_budget import estimate_messages_tokens
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentStatus,
    FallbackDecision,
    ToolName,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import (
    ChatMessage,
    ChatRole,
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    BusinessRecordNotFound,
    UserContext,
)


def make_chunk() -> Chunk:
    content = "P5 员工北京住宿标准为 550 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000000301",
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


class FakeAgenticLLM:
    def __init__(
        self,
        native_calls: list[list[ToolCall]] | None = None,
        *,
        final_answer: GroundedAnswer | None = None,
        fallback: FallbackDecision | None = None,
        native_usage: TokenUsage | None = None,
        final_usage: TokenUsage | None = None,
        native_usages: list[TokenUsage] | None = None,
    ) -> None:
        self.native_calls = native_calls or []
        self.final_answer = final_answer or GroundedAnswer(
            answer="最终答案（C1、B1）",
            answerable=True,
            citations=["C1", "B1"],
        )
        self.fallback = fallback
        self.native_usage = native_usage or TokenUsage(
            prompt_tokens=2, completion_tokens=1, total_tokens=3
        )
        self.native_usages = list(native_usages or [])
        self.final_usage = final_usage or TokenUsage(
            prompt_tokens=5, completion_tokens=2, total_tokens=7
        )
        self.native_count = 0
        self.final_count = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        self.native_count += 1
        calls = self.native_calls.pop(0) if self.native_calls else []
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=(
                self.native_usages.pop(0)
                if self.native_usages
                else self.native_usage
            ),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, response_model, **kwargs):
        if response_model is FallbackDecision:
            assert self.fallback is not None
            return SimpleNamespace(
                data=self.fallback,
                usage=self.final_usage,
            )
        self.final_count += 1
        return SimpleNamespace(
            data=self.final_answer,
            usage=self.final_usage,
        )


class FakeAgenticRAG:
    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        *,
        token_usage: dict[str, int] | None = None,
        token_usage_available: dict[str, bool] | None = None,
        rerank_status: str | None = None,
    ) -> None:
        self.chunks = chunks or [make_chunk()]
        self.settings = make_settings()
        self.queries: list[str] = []
        self.token_usage = token_usage or {"query_embedding": 4}
        self.token_usage_available = token_usage_available or {
            "query_embedding": True
        }
        self.rerank_status = rerank_status

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        self.queries.append(query)
        details = (
            {"rerank_status": self.rerank_status}
            if self.rerank_status is not None
            else None
        )
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=self.chunks,
            scores={chunk.chunk_id: 0.9 for chunk in self.chunks},
            token_usage=self.token_usage,
            token_usage_available=self.token_usage_available,
            retrieval_details=details,
            latencies_ms={"query_embedding_ms": 1.0, "retrieval_ms": 2.0},
        )


def deps(llm: FakeAgenticLLM, rag: FakeAgenticRAG | None = None) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,  # type: ignore[arg-type]
        rag_pipeline=rag or FakeAgenticRAG(),  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        top_k=5,
        current_date=date(2026, 12, 16),
    )


def test_agentic_profile_then_dynamic_knowledge_query(monkeypatch) -> None:
    profile_call = ToolCall(id="c1", name="get_employee_profile", arguments={})
    search_call = ToolCall(
        id="c2",
        name="search_knowledge",
        arguments={"query": "P5 员工北京住宿标准"},
    )
    llm = FakeAgenticLLM([[profile_call], [search_call], []])
    rag = FakeAgenticRAG()

    def fake_execute(dependencies, tool_name, args):
        assert tool_name == ToolName.GET_EMPLOYEE_PROFILE
        return {
            "employee_id": "E0002",
            "full_name": "文辉",
            "department": "hr",
            "job_level": "P5",
            "role": "employee",
            "manager_id": "E0001",
            "hire_date": "2018-02-15",
            "status": "active",
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("我的北京住宿标准是多少？", deps(llm, rag))

    assert result.status == AgentStatus.SUCCESS
    assert result.intent == AgentIntent.AGENTIC
    assert result.iterations == 3
    assert result.tool_call_count == 2
    assert result.retrieval_count == 1
    assert rag.queries == ["P5 员工北京住宿标准"]
    assert [chunk.chunk_id for chunk in result.knowledge_chunks] == [
        "chk_0000000000000301"
    ]
    assert result.business_evidence[0]["tool_name"] == "get_employee_profile"
    assert [(item.label, item.tool_name) for item in result.business_sources] == [
        ("B1", ToolName.GET_EMPLOYEE_PROFILE)
    ]
    assert [item.chunk_id for item in result.citations] == [
        "chk_0000000000000301"
    ]
    assert "最终答案" in result.answer
    nodes = [entry["node"] for entry in result.execution_trace]
    assert nodes.count("decide") == 3
    assert nodes.count("execute_tools") == 2
    assert nodes[-1] == "respond"


def test_agentic_multiple_tools_in_one_decision(monkeypatch) -> None:
    calls = [
        ToolCall(id="c1", name="get_employee_profile", arguments={}),
        ToolCall(id="c2", name="search_knowledge", arguments={}),
    ]
    llm = FakeAgenticLLM([calls, []])
    rag = FakeAgenticRAG()

    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, args: {
            "employee_id": "E0002",
            "job_level": "P5",
        },
    )
    result = run_agentic("综合分析住宿标准", deps(llm, rag))

    assert result.status == AgentStatus.SUCCESS
    assert result.iterations == 2
    assert result.tool_call_count == 2
    assert result.retrieval_count == 1
    assert len(result.business_sources) == 1
    assert len(result.citations) == 1


def test_agentic_budget_exhaustion(monkeypatch) -> None:
    calls = [
        [ToolCall(id=f"c{i}", name="search_knowledge", arguments={"query": f"q{i}"})]
        for i in range(1, 6)
    ]
    llm = FakeAgenticLLM(calls)
    rag = FakeAgenticRAG()
    result = run_agentic("不断检索", deps(llm, rag))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.retrieval_count == 3
    assert result.requested_retrieval_count == 4
    assert result.executed_tool_call_count == 3
    assert result.skipped_tool_call_count == 1
    assert result.answer
    assert llm.final_count == 0


def test_agentic_duplicate_call_is_not_reexecuted(monkeypatch) -> None:
    call = ToolCall(id="c1", name="get_leave_balance", arguments={})
    duplicate = ToolCall(id="c2", name="get_leave_balance", arguments={})
    llm = FakeAgenticLLM(
        [[call], [duplicate], []],
        final_answer=GroundedAnswer(
            answer="2026 年年假余额 10 天。",
            answerable=True,
            citations=["B1"],
        ),
    )
    executed = 0

    def fake_execute(dependencies, tool_name, args):
        nonlocal executed
        executed += 1
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("我的年假", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert executed == 1
    assert result.tool_call_count == 2
    assert len(result.business_evidence) == 1
    assert any(
        entry.get("tool_name") == "get_leave_balance"
        and entry.get("status") == "duplicate_skipped"
        for entry in result.execution_trace
    )


def test_agentic_permission_denied_stops_loop(monkeypatch) -> None:
    call = ToolCall(
        id="c1",
        name="get_leave_balance",
        arguments={"employee_id": "E0001"},
    )
    llm = FakeAgenticLLM([[call], []])

    def fake_execute(dependencies, tool_name, args):
        raise BusinessPermissionError("当前用户无权访问该员工数据")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("查询 E0001 年假", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.PERMISSION_DENIED
    assert result.iterations == 1
    assert result.answer == "当前身份无权访问该业务数据。"
    assert llm.final_count == 0
    assert llm.native_count == 1


def test_agentic_not_found_stops_loop(monkeypatch) -> None:
    call = ToolCall(
        id="c1",
        name="get_approval_status",
        arguments={"expense_id": "EXP-9999"},
    )
    llm = FakeAgenticLLM([[call], []])

    def fake_execute(dependencies, tool_name, args):
        raise BusinessRecordNotFound("报销记录不存在：EXP-9999")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("查询审批", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.NOT_FOUND
    assert "EXP-9999" in result.answer
    assert llm.final_count == 0


def test_agentic_invalid_citation_is_not_success(monkeypatch) -> None:
    search = ToolCall(id="c1", name="search_knowledge", arguments={})
    llm = FakeAgenticLLM(
        [[search], []],
        final_answer=GroundedAnswer(
            answer="未校验答案",
            answerable=True,
            citations=["C99"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("知识问题", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.ERROR
    assert result.answer == "Agent 执行失败，请稍后重试。"
    assert result.citations == []


def test_agentic_no_evidence_uses_fallback_direct() -> None:
    llm = FakeAgenticLLM(
        [[]],
        fallback=FallbackDecision(intent="direct", message="你好，我可以查询制度。"),
    )
    result = run_agentic("你好", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert result.answer == "你好，我可以查询制度。"
    assert result.knowledge_chunks == []


def test_session_carries_year_to_next_target(monkeypatch) -> None:
    first = [
        ToolCall(id="c1", name="get_leave_balance", arguments={"year": 2025}),
        [],
    ]
    second = [
        ToolCall(
            id="c2",
            name="get_leave_balance",
            arguments={"employee_id": "E0012"},
        ),
        [],
    ]
    llm = FakeAgenticLLM(
        [[first[0]], [second[0]], []],
        final_answer=GroundedAnswer(
            answer="2025 年余额已查询。",
            answerable=True,
            citations=["B1"],
        ),
    )
    seen: list[dict[str, Any]] = []

    def fake_execute(dependencies, tool_name, args):
        seen.append(dict(args))
        if args.get("employee_id") is None:
            raise BusinessRecordNotFound("年假余额不存在")
        return {
            "employee_id": "E0012",
            "year": 2025,
            "total_days": 10,
            "used_days": 3,
            "remaining_days": 7,
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    manager = UserContext(
        employee_id="E0011",
        role=Role.MANAGER,
        department=DepartmentId.FINANCE,
    )
    session = make_session(
        llm,
        FakeSessionDB(
            {
                "E0011": {
                    "employee_id": "E0011",
                    "role": "manager",
                    "department": "finance",
                },
                "E0012": {
                    "employee_id": "E0012",
                    "role": "employee",
                    "department": "finance",
                },
            }
        ),
        manager,
    )

    first_result = session.ask("查询我 2025 年的年假余额。")
    second_result = session.ask("查询 E0012 的年假余额。")

    assert first_result.status == AgentStatus.NOT_FOUND
    assert session.default_year == 2025
    assert second_result.status == AgentStatus.SUCCESS
    assert seen[0]["year"] == 2025
    assert seen[1]["employee_id"] == "E0012"
    assert seen[1]["year"] == 2025
    assert len(session.history) <= 8
    assert session.history[0].role.value == "user"
    assert session.history[-1].role.value == "assistant"
    assert session.token_usage["agent_decide_total"] == 9
    assert session.token_usage["agent_answer_total"] == 7
    assert second_result.session_token_usage["agent_decide_total"] == 9
    assert second_result.session_token_usage["agent_answer_total"] == 7


def test_sessions_are_isolated() -> None:
    first = ChatSession(
        AgentDependencies(
            llm_client=FakeAgenticLLM(),  # type: ignore[arg-type]
            rag_pipeline=FakeAgenticRAG(),  # type: ignore[arg-type]
            db_client=object(),  # type: ignore[arg-type]
            user_context=UserContext(
                employee_id="E0002",
                role=Role.EMPLOYEE,
                department=DepartmentId.HR,
            ),
        )
    )
    second = ChatSession(
        AgentDependencies(
            llm_client=FakeAgenticLLM(),  # type: ignore[arg-type]
            rag_pipeline=FakeAgenticRAG(),  # type: ignore[arg-type]
            db_client=object(),  # type: ignore[arg-type]
            user_context=UserContext(
                employee_id="E0011",
                role=Role.MANAGER,
                department=DepartmentId.FINANCE,
            ),
        )
    )
    first.default_year = 2025

    assert second.default_year is None
    assert second.history == []


def test_agentic_expense_sources_include_record_ids(monkeypatch) -> None:
    call = ToolCall(
        id="c1",
        name="get_expense_claims",
        arguments={"limit": 2},
    )
    llm = FakeAgenticLLM(
        [[call], []],
        final_answer=GroundedAnswer(
            answer="查得两条报销记录（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, args: [
            {"expense_id": "EXP-0002", "amount_cny": "100.00"},
            {"expense_id": "EXP-0001", "amount_cny": "50.00"},
        ],
    )
    result = run_agentic("我的报销", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert result.business_sources[0].source_ids == ["EXP-0001", "EXP-0002"]


def test_agentic_ambiguous_year_requires_clarification(monkeypatch) -> None:
    call = ToolCall(id="c1", name="get_leave_balance", arguments={})
    llm = FakeAgenticLLM([[call], []])

    def fail_execute(*args):
        raise AssertionError("存在年份冲突时不得执行年假工具")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fail_execute)
    result = run_agentic("查询 2024 年和 2025 年的年假", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.CLARIFICATION_REQUIRED
    assert result.answer == "请明确要查询哪一年的年假余额"
    assert result.business_evidence == []


def test_session_history_is_trimmed() -> None:
    llm = FakeAgenticLLM(
        [[] for _ in range(6)],
        fallback=FallbackDecision(intent="direct", message="你好。"),
    )
    session = make_session(
        llm,
        FakeSessionDB(
            {
                "E0002": {
                    "employee_id": "E0002",
                    "role": "employee",
                    "department": "hr",
                }
            }
        ),
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )

    for index in range(6):
        result = session.ask(f"你好 {index}")
        assert result.status == AgentStatus.SUCCESS

    assert len(session.history) == 8


def test_agentic_retrieval_failure_returns_error(monkeypatch) -> None:
    class BrokenRAG(FakeAgenticRAG):
        def retrieve(self, query, role, **kwargs):
            raise RuntimeError("Qdrant unavailable")

    call = ToolCall(id="c1", name="search_knowledge", arguments={"query": "制度"})
    llm = FakeAgenticLLM([[call], []])
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("查询制度", deps(llm, BrokenRAG()))

    assert result.status == AgentStatus.ERROR
    assert result.answer == "Agent 执行失败，请稍后重试。"
    assert "Qdrant unavailable" in (result.error or "")


def test_agentic_token_usage_and_evidence_stats(monkeypatch) -> None:
    profile_call = ToolCall(id="c1", name="get_employee_profile", arguments={})
    search_call = ToolCall(id="c2", name="search_knowledge", arguments={})
    llm = FakeAgenticLLM([[profile_call], [search_call], []])
    rag = FakeAgenticRAG(
        token_usage={"query_embedding": 4, "rerank": 9},
        token_usage_available={"query_embedding": True, "rerank": True},
        rerank_status="success",
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0002", "job_level": "P5"},
    )
    result = run_agentic("综合分析", deps(llm, rag))

    assert result.token_usage["agent_decide_prompt"] == 6
    assert result.token_usage["agent_decide_completion"] == 3
    assert result.token_usage["agent_decide_total"] == 9
    assert result.token_usage["agent_answer_prompt"] == 5
    assert result.token_usage["agent_answer_completion"] == 2
    assert result.token_usage["agent_answer_total"] == 7
    assert result.token_usage["query_embedding"] == 4
    assert result.token_usage["rerank"] == 9
    assert all(result.token_usage_available.values())
    assert result.evidence_stats == {
        "retrieved_knowledge_chunks": 1,
        "context_knowledge_chunks": 1,
        "dropped_knowledge_chunks": 0,
        "retrieved_business_evidence": 1,
        "context_business_evidence": 1,
        "dropped_business_evidence": 0,
        "cited_knowledge_chunks": 1,
        "cited_business_sources": 1,
    }
    search_trace = next(
        entry
        for entry in result.execution_trace
        if entry.get("tool_name") == "search_knowledge"
    )
    assert search_trace["query"] == "综合分析"
    assert search_trace["returned_chunk_ids"] == ["chk_0000000000000301"]
    assert search_trace["new_chunk_ids"] == ["chk_0000000000000301"]
    assert search_trace["duplicate_evidence_count"] == 0
    assert search_trace["rerank_status"] == "success"
    assert search_trace["retrieval_token_usage"] == {
        "query_embedding": 4,
        "rerank": 9,
    }
    assert search_trace["elapsed_ms"] >= 0


def test_agentic_mixed_task_protects_business_evidence_budget(monkeypatch) -> None:
    chunks = [
        make_chunk().model_copy(
            update={
                "chunk_id": f"chk_00000000000004{index:02d}",
                "document_id": f"FIN-{index:03d}",
                "title": f"制度 {index}",
                "section": f"章节{index}",
                "content": "住宿标准与报销规则说明。" * 30,
                "char_start": 0,
                "char_end": len("住宿标准与报销规则说明。" * 30),
            }
        )
        for index in range(1, 5)
    ]
    rag = FakeAgenticRAG(chunks=chunks)
    rag.settings = make_settings().model_copy(update={"rag_max_context_chars": 3000})
    search_call = ToolCall(id="c1", name="search_knowledge", arguments={"query": "住宿标准"})
    expense_call = ToolCall(id="c2", name="get_expense_claims", arguments={})
    llm = FakeAgenticLLM(
        [[search_call, expense_call], []],
        final_answer=GroundedAnswer(
            answer="结合制度与报销记录判断 [C1][B1]。",
            answerable=True,
            citations=["C1", "B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: [
            {
                "expense_id": "EXP-0002",
                "employee_id": "E0002",
                "category": "travel",
                "amount_cny": "800.00",
                "approved_amount_cny": "700.00",
                "accommodation_cap_cny": "800.00",
                "trip_nights": 2,
                "status": "approved",
            }
        ],
    )
    result = run_agentic(
        "结合制度标准和我的报销记录，判断住宿是否超标。",
        deps(llm, rag),
    )
    assert result.status == AgentStatus.SUCCESS
    assert "C1" in result.answer and "B1" in result.answer
    assert [item.label for item in result.citations] == ["C1"]
    assert [item.label for item in result.business_sources] == ["B1"]
    assert result.evidence_stats["retrieved_knowledge_chunks"] == 4
    assert result.evidence_stats["context_knowledge_chunks"] >= 1
    assert result.evidence_stats["dropped_knowledge_chunks"] >= 1
    assert result.evidence_stats["retrieved_business_evidence"] == 1
    assert result.evidence_stats["context_business_evidence"] == 1
    assert result.evidence_stats["dropped_business_evidence"] == 0


def test_agentic_required_business_evidence_over_budget_blocks_conclusion(
    monkeypatch,
) -> None:
    rag = FakeAgenticRAG()
    rag.settings = make_settings().model_copy(update={"rag_max_context_chars": 50})
    call = ToolCall(id="c1", name="get_expense_claims", arguments={})
    llm = FakeAgenticLLM([[call], []])
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: [
            {
                "expense_id": "EXP-0002",
                "employee_id": "E0002",
                "category": "travel",
                "amount_cny": "800.00",
                "approved_amount_cny": "700.00",
                "accommodation_cap_cny": "800.00",
                "trip_nights": 2,
                "status": "approved",
            }
        ],
    )
    result = run_agentic("查询我的报销记录", deps(llm, rag))
    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert "必要业务证据超出上下文预算" in result.answer
    assert result.citations == []
    assert result.business_sources == []
    assert llm.final_count == 0
    assert result.evidence_stats["retrieved_business_evidence"] == 1
    assert result.evidence_stats["context_business_evidence"] == 0
    assert result.evidence_stats["dropped_business_evidence"] == 1


def test_session_history_token_budget_keeps_recent_complete_turns() -> None:
    session = make_session(
        FakeAgenticLLM(),
        FakeSessionDB(
            {
                "E0002": {
                    "employee_id": "E0002",
                    "role": "employee",
                    "department": "hr",
                }
            }
        ),
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    turns = [
        [
            ChatMessage(role=ChatRole.USER, content="第一轮问题"),
            ChatMessage(role=ChatRole.ASSISTANT, content="第一轮回答内容"),
        ],
        [
            ChatMessage(role=ChatRole.USER, content="第二轮问题"),
            ChatMessage(role=ChatRole.ASSISTANT, content="第二轮回答内容"),
        ],
        [
            ChatMessage(role=ChatRole.USER, content="第三轮问题"),
            ChatMessage(role=ChatRole.ASSISTANT, content="第三轮回答内容"),
        ],
    ]
    session.history = [message for turn in turns for message in turn]
    session.history_token_budget_tokens = estimate_messages_tokens(
        [*turns[1], *turns[2]]
    )
    session._trim_history()
    assert [message.content for message in session.history] == [
        "第二轮问题",
        "第二轮回答内容",
        "第三轮问题",
        "第三轮回答内容",
    ]

    only_last_tokens = estimate_messages_tokens(turns[2])
    session.history = [message for turn in turns for message in turn]
    session.history_token_budget_tokens = only_last_tokens + 1
    session._trim_history()
    assert [message.content for message in session.history] == [
        "第三轮问题",
        "第三轮回答内容",
    ]

    session.history = [message for turn in turns for message in turn]
    session.history_token_budget_tokens = only_last_tokens - 1
    session._trim_history()
    assert session.history == []


def test_session_history_trim_preserves_tool_call_pairing() -> None:
    session = make_session(
        FakeAgenticLLM(),
        FakeSessionDB(
            {
                "E0002": {
                    "employee_id": "E0002",
                    "role": "employee",
                    "department": "hr",
                }
            }
        ),
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    tool_call = ToolCall(
        id="call-1",
        name="get_leave_balance",
        arguments={},
    )
    old_turn = [
        ChatMessage(role=ChatRole.USER, content="旧问题"),
        ChatMessage(role=ChatRole.ASSISTANT, content="旧回答"),
    ]
    tool_turn = [
        ChatMessage(role=ChatRole.USER, content="查询年假"),
        ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[tool_call]),
        ChatMessage(
            role=ChatRole.TOOL,
            content='{"remaining_days":8}',
            tool_call_id="call-1",
        ),
        ChatMessage(role=ChatRole.ASSISTANT, content="剩余 8 天"),
    ]
    session.history = [*old_turn, *tool_turn]
    session.history_token_budget_tokens = estimate_messages_tokens(tool_turn)
    session._trim_history()
    assert [message.role for message in session.history] == [
        ChatRole.USER,
        ChatRole.ASSISTANT,
        ChatRole.TOOL,
        ChatRole.ASSISTANT,
    ]
    assert session.history[1].tool_calls[0].id == "call-1"
    assert session.history[2].tool_call_id == "call-1"
    LLMClient._validate_tool_sequence(session.history)


def test_session_reads_history_token_budget_from_settings() -> None:
    rag = FakeAgenticRAG()
    rag.settings = make_settings().model_copy(update={"llm_history_token_budget": 123})
    session = ChatSession(
        AgentDependencies(
            llm_client=FakeAgenticLLM(),  # type: ignore[arg-type]
            rag_pipeline=rag,  # type: ignore[arg-type]
            db_client=FakeSessionDB({}),  # type: ignore[arg-type]
            user_context=UserContext(
                employee_id="E0002",
                role=Role.EMPLOYEE,
                department=DepartmentId.HR,
            ),
        )
    )
    assert session.history_token_budget_tokens == 123


def test_agentic_missing_usage_is_not_zero() -> None:
    unavailable = TokenUsage(usage_available=False)
    llm = FakeAgenticLLM(
        [[]],
        fallback=FallbackDecision(intent="direct", message="你好。"),
        native_usage=unavailable,
        final_usage=unavailable,
    )
    result = run_agentic("你好", deps(llm, FakeAgenticRAG()))

    assert "agent_decide_total" not in result.token_usage
    assert "agent_fallback_total" not in result.token_usage
    assert result.token_usage_available["agent_decide_total"] is False
    assert result.token_usage_available["agent_fallback_total"] is False


def test_agentic_inline_citations_are_added(monkeypatch) -> None:
    search = ToolCall(id="c1", name="search_knowledge", arguments={})
    llm = FakeAgenticLLM(
        [[search], []],
        final_answer=GroundedAnswer(
            answer="北京 P5 住宿标准为 550 元/晚。",
            answerable=True,
            citations=["C1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("北京住宿标准", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert result.answer.endswith("（引用：C1）")
    assert [item.label for item in result.citations] == ["C1"]


def test_agentic_inline_unknown_label_fails(monkeypatch) -> None:
    search = ToolCall(id="c1", name="search_knowledge", arguments={})
    llm = FakeAgenticLLM(
        [[search], []],
        final_answer=GroundedAnswer(
            answer="错误引用 C99。",
            answerable=True,
            citations=["C1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("北京住宿标准", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.ERROR
    assert result.answer == "Agent 执行失败，请稍后重试。"


def test_agentic_permission_skips_remaining_calls(monkeypatch) -> None:
    calls = [
        ToolCall(
            id="c1",
            name="get_employee_profile",
            arguments={"employee_id": "E0001"},
        ),
        ToolCall(
            id="c2",
            name="get_leave_balance",
            arguments={"employee_id": "E0001"},
        ),
    ]
    llm = FakeAgenticLLM([calls])

    def fake_execute(*args):
        raise BusinessPermissionError("当前用户无权访问该员工数据")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("查询 E0001", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.PERMISSION_DENIED
    assert result.requested_tool_call_count == 2
    assert result.executed_tool_call_count == 1
    assert result.skipped_tool_call_count == 1
    assert result.tool_call_count == 2


def test_agentic_expense_computed_summary(monkeypatch) -> None:
    call = ToolCall(id="c1", name="get_expense_claims", arguments={})
    llm = FakeAgenticLLM(
        [[call], []],
        final_answer=GroundedAnswer(
            answer="报销汇总（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: [
            {
                "expense_id": "EXP-0002",
                "employee_id": "E0002",
                "category": "travel",
                "amount_cny": "800.00",
                "approved_amount_cny": "700.00",
                "accommodation_cap_cny": "800.00",
                "trip_nights": 2,
            },
            {
                "expense_id": "EXP-0001",
                "employee_id": "E0002",
                "category": "office",
                "amount_cny": "100.00",
                "approved_amount_cny": "0.00",
            },
        ],
    )
    result = run_agentic("报销汇总", deps(llm, FakeAgenticRAG()))

    computed = result.business_evidence[0]["computed"]
    assert computed["total_amount_cny"] == "900.00"
    assert computed["total_approved_amount_cny"] == "700.00"
    assert computed["latest_travel"]["expense_id"] == "EXP-0002"
    assert computed["latest_travel"]["cap_per_night_cny"] == "400.00"
    assert computed["latest_travel"]["amount_within_cap"] is True


class FakeSessionDB:
    def __init__(
        self,
        rows: dict[str, dict[str, str]],
        *,
        error: Exception | None = None,
    ) -> None:
        self.rows = rows
        self.error = error

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        if self.error is not None:
            raise self.error
        row = self.rows.get(str(params[0]))
        if row is None:
            return None
        return {"status": "active", **row}


def make_session(
    llm: FakeAgenticLLM,
    db: FakeSessionDB,
    user: UserContext,
) -> ChatSession:
    return ChatSession(
        AgentDependencies(
            llm_client=llm,  # type: ignore[arg-type]
            rag_pipeline=FakeAgenticRAG(),  # type: ignore[arg-type]
            db_client=db,  # type: ignore[arg-type]
            user_context=user,
        )
    )


def test_session_permission_change_clears_history(monkeypatch) -> None:
    db = FakeSessionDB(
        {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            }
        }
    )
    llm = FakeAgenticLLM(
        [
            [ToolCall(id="c1", name="get_employee_profile", arguments={})],
            [],
            [],
        ],
        final_answer=GroundedAnswer(
            answer="文辉，P1（B1）。",
            answerable=True,
            citations=["B1"],
        ),
        fallback=FallbackDecision(intent="direct", message="新会话。"),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0002", "job_level": "P1"},
    )
    session = make_session(
        llm,
        db,
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    first = session.ask("我的职级？")
    assert first.status == AgentStatus.SUCCESS
    assert len(session.business_evidence) == 1

    db.rows["E0002"]["role"] = "manager"
    db.rows["E0002"]["employee_id"] = "E0002"
    second = session.ask("继续")

    assert second.status == AgentStatus.SUCCESS
    assert second.answer == "新会话。"
    assert session.history[0].content == "继续"
    assert session.business_evidence == []
    assert session.default_year is None


def test_session_cross_department_evidence_is_invalidated(monkeypatch) -> None:
    db = FakeSessionDB(
        {
            "E0011": {
                "employee_id": "E0011",
                "role": "manager",
                "department": "finance",
            },
            "E0012": {
                "employee_id": "E0012",
                "role": "employee",
                "department": "finance",
            },
        }
    )
    llm = FakeAgenticLLM(
        [
            [
                ToolCall(
                    id="c1",
                    name="get_employee_profile",
                    arguments={"employee_id": "E0012"},
                )
            ],
            [],
            [],
        ],
        final_answer=GroundedAnswer(
            answer="E0012 职级 P1（B1）。",
            answerable=True,
            citations=["B1"],
        ),
        fallback=FallbackDecision(intent="direct", message="已清理。"),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0012", "job_level": "P1"},
    )
    user = UserContext(
        employee_id="E0011",
        role=Role.MANAGER,
        department=DepartmentId.FINANCE,
    )
    session = make_session(llm, db, user)
    assert session.ask("查询 E0012").status == AgentStatus.SUCCESS

    db.rows["E0012"]["department"] = "admin"
    second = session.ask("继续")

    assert second.answer == "已清理。"
    assert session.history[0].content == "继续"
    assert session.business_evidence == []


def test_session_expired_facts_clear_history(monkeypatch) -> None:
    db = FakeSessionDB(
        {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            }
        }
    )
    llm = FakeAgenticLLM(
        [
            [ToolCall(id="c1", name="get_employee_profile", arguments={})],
            [],
            [],
        ],
        final_answer=GroundedAnswer(
            answer="文辉，P1（B1）。",
            answerable=True,
            citations=["B1"],
        ),
        fallback=FallbackDecision(intent="direct", message="事实已过期。"),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0002", "job_level": "P1"},
    )
    session = make_session(
        llm,
        db,
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    session.ask("我的职级？")
    session.fact_ttl_seconds = 0

    second = session.ask("继续")

    assert second.answer == "事实已过期。"
    assert session.history[0].content == "继续"
    assert session.business_evidence == []


def test_session_history_text_cleared_without_structured_facts() -> None:
    db = FakeSessionDB(
        {
            "E0011": {
                "employee_id": "E0011",
                "role": "manager",
                "department": "finance",
            },
            "E0012": {
                "employee_id": "E0012",
                "role": "employee",
                "department": "admin",
            },
        }
    )
    session = make_session(
        FakeAgenticLLM(),
        db,
        UserContext(
            employee_id="E0011",
            role=Role.MANAGER,
            department=DepartmentId.FINANCE,
        ),
    )
    session.history = [ChatMessage(role="user", content="E0012 的历史敏感问题")]
    session.history_targets = {"E0012"}

    assert session._validated_business_evidence() == []
    assert session.history == []
    assert session.history_targets == set()


def test_agentic_unknown_business_id_fails(monkeypatch) -> None:
    call = ToolCall(id="c1", name="get_expense_claims", arguments={})
    llm = FakeAgenticLLM(
        [[call], []],
        final_answer=GroundedAnswer(
            answer="记录 EXP-9999 已批准（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: [
            {
                "expense_id": "EXP-0001",
                "employee_id": "E0002",
                "category": "office",
                "amount_cny": "100.00",
                "approved_amount_cny": "100.00",
            }
        ],
    )
    result = run_agentic("报销记录", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.ERROR
    assert result.answer == "Agent 执行失败，请稍后重试。"


def test_session_identity_database_error_fails_closed(monkeypatch) -> None:
    db = FakeSessionDB({}, error=RuntimeError("db unavailable"))
    llm = FakeAgenticLLM([[]], fallback=FallbackDecision(intent="direct", message="不应执行"))
    rag = FakeAgenticRAG()
    calls = 0

    def fake_business(*args):
        nonlocal calls
        calls += 1
        raise AssertionError("身份失败后不得调用业务工具")

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_business)
    session = make_session(
        llm,
        db,
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    result = session.ask("我的职级？")

    assert result.status == AgentStatus.ERROR
    assert result.answer == "身份验证失败，请稍后重试。"
    assert result.execution_trace[0]["node"] == "identity_refresh"
    assert llm.native_count == 0
    assert llm.final_count == 0
    assert rag.queries == []
    assert calls == 0
    assert session.history == []
    assert session.business_evidence == []


def test_session_employee_missing_or_inactive_is_denied(monkeypatch) -> None:
    for rows in (
        {},
        {"E0002": {"employee_id": "E0002", "role": "employee", "department": "hr", "status": "terminated"}},
    ):
        db = FakeSessionDB(rows)
        llm = FakeAgenticLLM([[]], fallback=FallbackDecision(intent="direct", message="不应执行"))
        rag = FakeAgenticRAG()
        calls = 0

        def fake_business(*args):
            nonlocal calls
            calls += 1
            raise AssertionError("身份失败后不得调用业务工具")

        monkeypatch.setattr(
            "enterpriseagent.agent.agentic._execute_business_tool", fake_business
        )
        session = make_session(
            llm,
            db,
            UserContext(
                employee_id="E0002",
                role=Role.EMPLOYEE,
                department=DepartmentId.HR,
            ),
        )
        result = session.ask("我的职级？")
        assert result.status == AgentStatus.PERMISSION_DENIED
        assert result.answer == "当前身份无效或已失效，请重新登录。"
        assert llm.native_count == 0
        assert llm.final_count == 0
        assert rag.queries == []
        assert calls == 0


def test_session_manager_changed_to_employee_clears_context(monkeypatch) -> None:
    db = FakeSessionDB(
        {
            "E0011": {
                "employee_id": "E0011",
                "role": "manager",
                "department": "finance",
            }
        }
    )
    llm = FakeAgenticLLM(
        [
            [ToolCall(id="c1", name="get_employee_profile", arguments={})],
            [],
            [],
        ],
        final_answer=GroundedAnswer(
            answer="管理者身份（B1）。",
            answerable=True,
            citations=["B1"],
        ),
        fallback=FallbackDecision(intent="direct", message="普通员工新请求。"),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0011", "job_level": "P5"},
    )
    session = make_session(
        llm,
        db,
        UserContext(
            employee_id="E0011",
            role=Role.MANAGER,
            department=DepartmentId.FINANCE,
        ),
    )
    assert session.ask("我的职级？").status == AgentStatus.SUCCESS
    assert len(session.business_evidence) == 1

    db.rows["E0011"]["role"] = "employee"
    result = session.ask("继续")

    assert result.status == AgentStatus.SUCCESS
    assert result.answer == "普通员工新请求。"
    assert session.deps.user_context.role == Role.EMPLOYEE
    assert session.business_evidence == []
    assert session.history[0].content == "继续"


def test_session_identity_recovers_after_failure(monkeypatch) -> None:
    db = FakeSessionDB(
        {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            }
        },
        error=RuntimeError("temporary failure"),
    )
    llm = FakeAgenticLLM(
        [[]],
        fallback=FallbackDecision(intent="direct", message="恢复后正常。"),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    session = make_session(
        llm,
        db,
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    failed = session.ask("第一次")
    assert failed.status == AgentStatus.ERROR
    assert llm.native_count == 0

    db.error = None
    recovered = session.ask("第二次")
    assert recovered.status == AgentStatus.SUCCESS
    assert recovered.answer == "恢复后正常。"
    assert session.history[0].content == "第二次"


def test_session_identity_interface_unavailable_fails_closed() -> None:
    session = ChatSession(
        AgentDependencies(
            llm_client=FakeAgenticLLM(),  # type: ignore[arg-type]
            rag_pipeline=FakeAgenticRAG(),  # type: ignore[arg-type]
            db_client=object(),  # type: ignore[arg-type]
            user_context=UserContext(
                employee_id="E0002",
                role=Role.EMPLOYEE,
                department=DepartmentId.HR,
            ),
        )
    )
    result = session.ask("我的职级？")

    assert result.status == AgentStatus.ERROR
    assert result.answer == "身份验证失败，请稍后重试。"
    assert result.error == "身份查询接口不可用"


def test_token_availability_accumulates_true_false_true(monkeypatch) -> None:
    true3 = TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    missing = TokenUsage(usage_available=False)
    true5 = TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    llm = FakeAgenticLLM(
        [
            [ToolCall(id="c1", name="get_employee_profile", arguments={})],
            [ToolCall(id="c2", name="search_knowledge", arguments={})],
            [],
        ],
        native_usages=[true3, missing, true5],
        final_usage=true5,
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0002", "job_level": "P5"},
    )
    result = run_agentic("综合分析", deps(llm, FakeAgenticRAG()))

    assert result.token_usage["agent_decide_prompt"] == 7
    assert result.token_usage["agent_decide_completion"] == 3
    assert result.token_usage["agent_decide_total"] == 10
    assert result.token_usage_available["agent_decide_prompt"] is False
    assert result.token_usage_available["agent_decide_total"] is False
    assert result.token_usage_available["agent_answer_total"] is True


def test_token_availability_false_then_true_keeps_incomplete(monkeypatch) -> None:
    missing = TokenUsage(usage_available=False)
    true3 = TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    llm = FakeAgenticLLM(
        [
            [ToolCall(id="c1", name="get_employee_profile", arguments={})],
            [],
        ],
        native_usages=[missing, true3],
        final_answer=GroundedAnswer(
            answer="职级 P1（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {"employee_id": "E0002", "job_level": "P1"},
    )
    result = run_agentic("我的职级", deps(llm, FakeAgenticRAG()))

    assert result.token_usage["agent_decide_total"] == 3
    assert result.token_usage_available["agent_decide_total"] is False


def test_token_availability_all_missing_has_no_fake_zero() -> None:
    missing = TokenUsage(usage_available=False)
    llm = FakeAgenticLLM(
        [[], []],
        fallback=FallbackDecision(intent="direct", message="你好。"),
        native_usages=[missing, missing],
        final_usage=missing,
    )
    result = run_agentic("你好", deps(llm, FakeAgenticRAG()))

    assert "agent_decide_total" not in result.token_usage
    assert "agent_fallback_total" not in result.token_usage
    assert result.token_usage_available["agent_decide_total"] is False
    assert result.token_usage_available["agent_fallback_total"] is False


def test_session_token_availability_accumulates_across_turns() -> None:
    missing = TokenUsage(usage_available=False)
    true3 = TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
    llm = FakeAgenticLLM(
        [[], []],
        fallback=FallbackDecision(intent="direct", message="你好。"),
        native_usages=[missing, true3],
        final_usage=true3,
    )
    session = make_session(
        llm,
        FakeSessionDB(
            {
                "E0002": {
                    "employee_id": "E0002",
                    "role": "employee",
                    "department": "hr",
                }
            }
        ),
        UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    first = session.ask("第一轮")
    assert first.token_usage_available["agent_decide_total"] is False

    second = session.ask("第二轮")
    assert second.session_token_usage["agent_decide_total"] == 3
    assert second.session_token_usage_available["agent_decide_total"] is False


def test_agentic_exactly_five_model_decisions(monkeypatch) -> None:
    calls = [
        [
            ToolCall(
                id=f"c{i}",
                name="get_employee_profile",
                arguments={"employee_id": f"E000{i}"},
            )
        ]
        for i in range(1, 5)
    ]
    calls.append([])
    llm = FakeAgenticLLM(
        calls,
        final_answer=GroundedAnswer(
            answer="达到五次决策（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, args: {
            "employee_id": args["employee_id"],
            "job_level": "P1",
        },
    )
    result = run_agentic("连续查询", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert result.iterations == 5
    assert result.requested_tool_call_count == 4
    assert result.executed_tool_call_count == 4
    assert llm.native_count == 5


def test_agentic_sixth_decision_is_budget_without_model_call(monkeypatch) -> None:
    calls = [
        [
            ToolCall(
                id=f"c{i}",
                name="get_employee_profile",
                arguments={"employee_id": f"E000{i}"},
            )
        ]
        for i in range(1, 6)
    ]
    llm = FakeAgenticLLM(calls)
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, args: {
            "employee_id": args["employee_id"],
            "job_level": "P1",
        },
    )
    result = run_agentic("连续查询", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.iterations == 5
    assert llm.native_count == 5
    assert result.requested_tool_call_count == 5
    assert result.executed_tool_call_count == 5


def test_agentic_batch_tool_budget_rejects_before_execution(monkeypatch) -> None:
    calls = [
        [
            ToolCall(
                id=f"c{i}",
                name="get_employee_profile",
                arguments={"employee_id": f"E00{i:02d}"},
            )
            for i in range(1, 10)
        ]
    ]
    llm = FakeAgenticLLM(calls)
    executed = 0

    def fake_execute(*args):
        nonlocal executed
        executed += 1
        return {"employee_id": "E0001"}

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("批量查询", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.requested_tool_call_count == 9
    assert result.executed_tool_call_count == 0
    assert result.skipped_tool_call_count == 9
    assert executed == 0


def test_agentic_batch_retrieval_budget_rejects_before_execution() -> None:
    calls = [
        [
            ToolCall(
                id=f"c{i}",
                name="search_knowledge",
                arguments={"query": f"制度 {i}"},
            )
            for i in range(1, 5)
        ]
    ]
    llm = FakeAgenticLLM(calls)
    rag = FakeAgenticRAG()
    result = run_agentic("多路检索", deps(llm, rag))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.requested_retrieval_count == 4
    assert result.retrieval_count == 0
    assert result.executed_tool_call_count == 0
    assert rag.queries == []


def test_agentic_equivalent_parameters_are_duplicate(monkeypatch) -> None:
    calls = [
        ToolCall(id="c1", name="get_expense_claims", arguments={}),
        ToolCall(
            id="c2",
            name="get_expense_claims",
            arguments={"limit": 20, "status": None, "category": None},
        ),
    ]
    llm = FakeAgenticLLM(
        [[*calls], []],
        final_answer=GroundedAnswer(
            answer="报销记录（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    executed = 0

    def fake_execute(*args):
        nonlocal executed
        executed += 1
        return [
            {
                "expense_id": "EXP-0001",
                "employee_id": "E0002",
                "category": "office",
                "amount_cny": "10.00",
                "approved_amount_cny": "10.00",
            }
        ]

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    result = run_agentic("报销", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.SUCCESS
    assert result.requested_tool_call_count == 2
    assert result.executed_tool_call_count == 1
    assert result.skipped_tool_call_count == 1
    assert result.duplicate_tool_call_count == 1
    assert executed == 1


def test_agentic_equivalent_resolved_year_is_duplicate(monkeypatch) -> None:
    calls = [
        ToolCall(id="c1", name="get_leave_balance", arguments={}),
        ToolCall(id="c2", name="get_leave_balance", arguments={"year": 2025}),
    ]
    llm = FakeAgenticLLM(
        [[*calls], []],
        final_answer=GroundedAnswer(
            answer="2025 年年假（B1）。",
            answerable=True,
            citations=["B1"],
        ),
    )
    executed = 0

    def fake_execute(*args):
        nonlocal executed
        executed += 1
        return {
            "employee_id": "E0002",
            "year": 2025,
            "total_days": 10,
            "used_days": 0,
            "remaining_days": 10,
        }

    monkeypatch.setattr("enterpriseagent.agent.agentic._execute_business_tool", fake_execute)
    base = deps(llm, FakeAgenticRAG())
    session_deps = AgentDependencies(
        llm_client=base.llm_client,
        rag_pipeline=base.rag_pipeline,
        db_client=base.db_client,
        user_context=base.user_context,
        top_k=base.top_k,
        current_date=base.current_date,
        default_year=2025,
    )
    result = run_agentic("我的年假", session_deps)

    assert result.status == AgentStatus.SUCCESS
    assert result.requested_tool_call_count == 2
    assert result.executed_tool_call_count == 1
    assert result.duplicate_tool_call_count == 1
    assert executed == 1


def test_retrieval_token_availability_accumulates_incomplete(monkeypatch) -> None:
    class SequencedRAG(FakeAgenticRAG):
        def __init__(self) -> None:
            super().__init__()
            self.sequence = [
                ({"query_embedding": 4}, {"query_embedding": True}),
                ({"query_embedding": 5}, {"query_embedding": False}),
            ]

        def retrieve(self, query, role, **kwargs):
            usage, available = self.sequence.pop(0)
            self.queries.append(query)
            return RetrievalResult(
                status="success",
                query=query,
                role=Role(role),
                strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
                chunks=self.chunks,
                scores={chunk.chunk_id: 0.9 for chunk in self.chunks},
                token_usage=usage,
                token_usage_available=available,
            )

    first = ToolCall(id="c1", name="search_knowledge", arguments={"query": "制度一"})
    second = ToolCall(id="c2", name="search_knowledge", arguments={"query": "制度二"})
    llm = FakeAgenticLLM(
        [[first], [second], []],
        final_answer=GroundedAnswer(
            answer="制度答案（C1）。",
            answerable=True,
            citations=["C1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("制度", deps(llm, SequencedRAG()))

    assert result.token_usage["query_embedding"] == 9
    assert result.token_usage_available["query_embedding"] is False
    assert result.retrieval_count == 2


def test_agentic_not_answerable_with_labels_is_insufficient(monkeypatch) -> None:
    search = ToolCall(id="c1", name="search_knowledge", arguments={})
    llm = FakeAgenticLLM(
        [[search], []],
        final_answer=GroundedAnswer(
            answer="无法确认（C1）。",
            answerable=False,
            citations=["C1"],
        ),
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {},
    )
    result = run_agentic("购房补贴", deps(llm, FakeAgenticRAG()))

    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.citations == []
    assert "C1" not in result.answer
