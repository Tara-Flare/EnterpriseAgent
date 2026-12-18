"""Phase 4.3.2 证据增益与检索终止策略测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from enterpriseagent.agent import AgentDependencies, run_agentic
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import AgentStatus, FallbackDecision
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage, ToolCall, ToolCallResponse
from enterpriseagent.tools.business import (
    BusinessPermissionError,
    BusinessRecordNotFound,
    UserContext,
)

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_chunk(index: int, *, section: str | None = None) -> Chunk:
    content = f"制度内容 {index}：住宿标准与审批规则说明。"
    return Chunk(
        chunk_id=f"chk_00000000000000{index:02d}",
        document_id=f"FIN-{index:03d}",
        title=f"制度 {index}",
        content=content,
        section=section or f"章节{index}",
        section_index=index,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path=f"data/documents/finance/FIN-{index:03d}_v1.0.md",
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


class FakeTerminationRAG:
    def __init__(
        self,
        chunks_by_query: dict[str, list[Chunk]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.chunks_by_query = chunks_by_query or {}
        self.error = error
        self.settings = SimpleNamespace(
            rag_max_context_chars=6000,
            adaptive_rag_mode="naive",
            enable_evidence_termination=False,
        )
        self.queries: list[str] = []

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        chunks = self.chunks_by_query.get(query, [])
        return RetrievalResult(
            status="success" if chunks else "insufficient_evidence",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=chunks,
            scores={chunk.chunk_id: 0.9 for chunk in chunks},
            token_usage={"query_embedding": 2},
            token_usage_available={"query_embedding": True},
            retrieval_details={"rerank_status": "success"},
            latencies_ms={"retrieval_ms": 1.0},
        )


class ScriptedLLM:
    def __init__(
        self,
        tool_responses: list[list[ToolCall]],
        *,
        answer: GroundedAnswer | None = None,
    ) -> None:
        self.tool_responses = list(tool_responses)
        self.answer = answer or GroundedAnswer(
            answer="根据证据回答。",
            answerable=True,
            citations=["C1"],
        )
        self.native_calls = 0
        self.structured_calls = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        index = self.native_calls
        self.native_calls += 1
        calls = self.tool_responses[index] if index < len(self.tool_responses) else []
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, model, **kwargs):
        self.structured_calls += 1
        usage = TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
        if model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(intent="direct", message="直接回答"),
                usage=usage,
            )
        return SimpleNamespace(data=self.answer, usage=usage)


def deps(llm: ScriptedLLM, rag: FakeTerminationRAG, *, enabled: bool) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,  # type: ignore[arg-type]
        rag_pipeline=rag,  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=USER,
        top_k=5,
        current_date=date(2026, 12, 16),
        enable_evidence_termination=enabled,
    )


def search(query: str, cid: str) -> ToolCall:
    return ToolCall(
        id=cid,
        name="search_knowledge",
        arguments={"query": query},
    )


def test_first_retrieval_sufficient_terminates_normally() -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM([[search("查询A", "c1")], []])
    rag = FakeTerminationRAG({"查询A": [chunk]})
    result = run_agentic("制度问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "evidence_sufficient"
    assert result.early_termination_triggered is False
    assert result.repeated_retrieval_count == 0
    assert result.no_progress_count == 0
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 1
    assert result.iterations == 2
    assert llm.native_calls == 2
    assert llm.structured_calls == 1
    entries = result.evidence_gain["knowledge_retrievals"]
    assert len(entries) == 1
    assert entries[0]["requested_query"] == "查询A"
    assert entries[0]["normalized_query"] == "查询A"
    assert entries[0]["returned_chunk_count"] == 1
    assert entries[0]["new_chunk_count"] == 1
    assert entries[0]["new_chunks"][0]["chunk_id"] == chunk.chunk_id
    assert entries[0]["new_document_sections"] == ["FIN-001/章节1@1.0"]
    assert result.evidence_gain["totals"]["new_chunks"] == 1


def test_two_retrievals_same_chunks_trigger_no_new_evidence_termination() -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询B", "c2")],
        ]
    )
    rag = FakeTerminationRAG({"查询A": [chunk], "查询B": [chunk]})
    result = run_agentic("制度问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert result.repeated_retrieval_count == 1
    assert result.no_progress_count == 1
    assert result.retrieval_count == 2
    assert result.requested_retrieval_count == 2
    assert result.iterations == 3
    assert llm.native_calls == 3
    entries = result.evidence_gain["knowledge_retrievals"]
    assert [entry["new_chunk_count"] for entry in entries] == [1, 0]
    assert [entry["duplicate_evidence_count"] for entry in entries] == [0, 1]
    assert result.evidence_gain["totals"]["duplicate_chunks"] == 1


def test_new_retrieval_evidence_resets_no_progress() -> None:
    chunk1 = make_chunk(1)
    chunk2 = make_chunk(2)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询B", "c2")],
            [],
        ],
        answer=GroundedAnswer(
            answer="结合两份制度回答。",
            answerable=True,
            citations=["C1", "C2"],
        ),
    )
    rag = FakeTerminationRAG(
        {"查询A": [chunk1], "查询B": [chunk1, chunk2]}
    )
    result = run_agentic("多跳制度问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "evidence_sufficient"
    assert result.early_termination_triggered is False
    assert result.repeated_retrieval_count == 0
    assert result.no_progress_count == 0
    assert result.retrieval_count == 2
    entries = result.evidence_gain["knowledge_retrievals"]
    assert [entry["new_chunk_count"] for entry in entries] == [1, 1]
    assert entries[1]["new_document_sections"] == ["FIN-002/章节2@1.0"]


def test_duplicate_retrieval_query_is_suppressed_before_execution() -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询A", "c2")],
        ]
    )
    rag = FakeTerminationRAG({"查询A": [chunk]})
    result = run_agentic("制度问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "duplicate_retrieval"
    assert result.early_termination_triggered is True
    assert result.repeated_retrieval_count == 1
    assert result.skipped_tool_call_count == 1
    assert result.duplicate_tool_call_count == 1
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 2
    assert result.requested_tool_call_count == (
        result.executed_tool_call_count + result.skipped_tool_call_count
    )
    assert rag.queries == ["查询A"]
    assert llm.native_calls == 2
    assert any(
        entry.get("status") == "suppressed_duplicate_retrieval"
        for entry in result.execution_trace
    )


def test_duplicate_evidence_with_business_tool_still_executes_business(
    monkeypatch,
) -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [
                search("查询B", "c2"),
                ToolCall(id="b1", name="get_leave_balance", arguments={}),
            ],
            [],
        ],
        answer=GroundedAnswer(
            answer="结合制度与余额回答。",
            answerable=True,
            citations=["C1", "B1"],
        ),
    )
    rag = FakeTerminationRAG({"查询A": [chunk], "查询B": [chunk]})
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, arguments: {
            "employee_id": "E0002",
            "year": 2026,
            "remaining_days": 8,
        },
    )
    result = run_agentic("结合制度和余额回答", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert result.retrieval_count == 2
    assert result.executed_tool_call_count == result.retrieval_count + 1
    assert result.business_evidence
    assert result.business_evidence[0]["tool_name"] == "get_leave_balance"
    assert result.evidence_gain["business_queries"][0]["new_fact_count"] == 1
    assert result.evidence_gain["totals"]["business_new_facts"] == 1
    assert llm.native_calls == 3


def test_redundant_retrieval_at_budget_does_not_drop_business_result(
    monkeypatch,
) -> None:
    chunks = [make_chunk(1), make_chunk(2), make_chunk(3)]
    llm = ScriptedLLM(
        [
            [
                search("查询A", "c1"),
                search("查询B", "c2"),
                search("查询C", "c3"),
            ],
            [
                search("查询A", "dup"),
                ToolCall(id="b1", name="get_leave_balance", arguments={}),
            ],
            [],
        ],
        answer=GroundedAnswer(
            answer="答复。",
            answerable=True,
            citations=["C1", "B1"],
        ),
    )
    rag = FakeTerminationRAG(
        {"查询A": [chunks[0]], "查询B": [chunks[1]], "查询C": [chunks[2]]}
    )
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, arguments: {
            "employee_id": "E0002",
            "year": 2026,
            "remaining_days": 8,
        },
    )
    result = run_agentic("多表格综合问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.retrieval_count == 3
    assert result.executed_tool_call_count == result.retrieval_count + 1
    assert result.requested_retrieval_count == 4
    assert result.duplicate_tool_call_count == 1
    assert result.skipped_tool_call_count == 1
    assert result.repeated_retrieval_count == 1
    assert result.termination_reason == "duplicate_retrieval"
    assert rag.queries == ["查询A", "查询B", "查询C"]
    assert result.business_evidence
    assert result.business_evidence[0]["result"]["remaining_days"] == 8


def test_unanswerable_no_evidence_refuses_without_extra_llm_fallback() -> None:
    llm = ScriptedLLM([[search("不存在的问题", "c1")]])
    rag = FakeTerminationRAG({})
    result = run_agentic("不存在的问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.INSUFFICIENT_EVIDENCE
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert result.no_progress_count == 1
    assert result.retrieval_count == 1
    assert result.requested_retrieval_count == 1
    assert result.answer == "现有授权证据不足以回答该问题。"
    assert llm.native_calls == 2
    assert llm.structured_calls == 0


def test_complex_task_keeps_budget_exhausted(monkeypatch) -> None:
    calls = [
        [
            ToolCall(
                id=f"c{index}",
                name="get_approval_status",
                arguments={"expense_id": f"EXP-000{index}"},
            )
        ]
        for index in range(1, 6)
    ]
    llm = ScriptedLLM(calls)
    rag = FakeTerminationRAG({})
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, arguments: {
            "approval_id": "APR-0001",
            "expense_id": arguments["expense_id"],
            "status": "approved",
        },
    )
    result = run_agentic("复杂连续查询", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.termination_reason == "budget_exhausted"
    assert result.error
    assert llm.native_calls == 5
    assert result.executed_tool_call_count == 5
    assert result.early_termination_triggered is False


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (BusinessPermissionError("无权访问"), AgentStatus.PERMISSION_DENIED),
        (BusinessRecordNotFound("不存在"), AgentStatus.NOT_FOUND),
    ],
)
def test_permission_and_not_found_are_not_rewritten(
    monkeypatch,
    error: Exception,
    expected_status: AgentStatus,
) -> None:
    llm = ScriptedLLM(
        [[ToolCall(id="b1", name="get_leave_balance", arguments={})]]
    )
    rag = FakeTerminationRAG({})

    def raise_error(*args):
        raise error

    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool", raise_error
    )
    result = run_agentic("业务查询", deps(llm, rag, enabled=True))
    assert result.status == expected_status
    assert result.termination_reason == expected_status.value
    assert result.status != AgentStatus.INSUFFICIENT_EVIDENCE


def test_retrieval_service_error_is_preserved() -> None:
    llm = ScriptedLLM([[search("查询", "c1")]])
    rag = FakeTerminationRAG(error=RuntimeError("retrieval unavailable"))
    result = run_agentic("制度问题", deps(llm, rag, enabled=True))
    assert result.status == AgentStatus.ERROR
    assert result.termination_reason == "error"
    assert result.error


def test_feature_off_preserves_original_decision_flow() -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询B", "c2")],
            [],
        ]
    )
    rag = FakeTerminationRAG({"查询A": [chunk], "查询B": [chunk]})
    result = run_agentic("制度问题", deps(llm, rag, enabled=False))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason is None
    assert result.early_termination_triggered is False
    assert result.retrieval_count == 2
    assert result.iterations == 3
    assert llm.native_calls == 3
    # 统计字段仍可诊断，但不改变旧决策流程
    assert result.no_progress_count == 1
    assert result.repeated_retrieval_count == 1


def test_no_new_evidence_terminates_knowledge_but_allows_later_business_tool(
    monkeypatch,
) -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询B", "c2")],
            [ToolCall(id="b1", name="get_leave_balance", arguments={})],
            [],
        ],
        answer=GroundedAnswer(
            answer="制度与余额结合答案。",
            answerable=True,
            citations=["C1", "B1"],
        ),
    )
    rag = FakeTerminationRAG({"查询A": [chunk], "查询B": [chunk]})
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda dependencies, tool_name, arguments: {
            "employee_id": "E0002",
            "year": 2026,
            "remaining_days": 8,
        },
    )
    result = run_agentic("结合制度和余额", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert rag.queries == ["查询A", "查询B"]
    assert result.retrieval_count == 2
    assert result.executed_tool_call_count == 3
    assert result.requested_tool_call_count == 3
    assert result.business_evidence
    assert result.business_evidence[0]["result"]["remaining_days"] == 8
    assert result.evidence_gain["totals"]["business_new_facts"] == 1
    assert llm.native_calls == 4


def test_knowledge_exhausted_suppresses_later_new_search_query() -> None:
    chunk = make_chunk(1)
    llm = ScriptedLLM(
        [
            [search("查询A", "c1")],
            [search("查询B", "c2")],
            [search("查询C", "c3")],
        ]
    )
    rag = FakeTerminationRAG(
        {
            "查询A": [chunk],
            "查询B": [chunk],
            "查询C": [chunk],
        }
    )
    result = run_agentic("制度问题", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.SUCCESS
    assert result.termination_reason == "no_new_evidence"
    assert result.early_termination_triggered is True
    assert rag.queries == ["查询A", "查询B"]
    assert result.retrieval_count == 2
    assert result.requested_retrieval_count == 3
    assert result.skipped_tool_call_count == 1
    assert result.repeated_retrieval_count == 2
    assert result.no_progress_count == 1
    assert any(
        entry.get("status") == "suppressed_knowledge_exhausted"
        for entry in result.execution_trace
    )
    assert llm.native_calls == 3


def test_retrieval_hard_budget_exhausted_is_preserved() -> None:
    llm = ScriptedLLM(
        [
            [
                search("查询A", "c1"),
                search("查询B", "c2"),
                search("查询C", "c3"),
                search("查询D", "c4"),
            ]
        ]
    )
    rag = FakeTerminationRAG({})
    result = run_agentic("超预算检索任务", deps(llm, rag, enabled=True))

    assert result.status == AgentStatus.BUDGET_EXHAUSTED
    assert result.termination_reason == "budget_exhausted"
    assert result.requested_retrieval_count == 4
    assert result.retrieval_count == 0
    assert result.requested_tool_call_count == 4
    assert result.executed_tool_call_count == 0
    assert result.skipped_tool_call_count == 4
    assert rag.queries == []
    assert llm.native_calls == 1
