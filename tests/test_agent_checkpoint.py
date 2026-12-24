"""P4.1 Agentic Graph Runtime Context 与 Checkpointer 测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from enterpriseagent.agent import (
    AgentDependencies,
    AgenticRuntimeContext,
    build_agentic_graph,
    run_agentic,
)
from enterpriseagent.agent.agentic import _initial_agentic_state
from enterpriseagent.agent.checkpoint import (
    AGENTIC_STATE_ALLOWED_MSGPACK_MODULES,
    CheckpointerConfigurationError,
    CheckpointerResource,
    build_agentic_serializer,
    create_memory_checkpointer,
    initialize_checkpointer,
    open_agent_checkpointer,
)
from enterpriseagent.api.service import build_resources
from enterpriseagent.config import Settings
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import (
    AgentStatus,
    BusinessEvidenceRef,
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
from enterpriseagent.tools.business import UserContext


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "final_top_k": 5,
        "rag_max_context_chars": 6000,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


def make_chunk() -> Chunk:
    content = "P5 员工北京住宿标准为 550 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000000401",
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


class FakeCheckpointLLM:
    def __init__(
        self,
        *,
        native_calls: list[list[ToolCall]] | None = None,
        answer: GroundedAnswer | None = None,
        fallback_message: str = "直接回答",
    ) -> None:
        self.native_calls = list(native_calls or [])
        self.answer = answer or GroundedAnswer(
            answer="最终答案 [C1][B1]",
            answerable=True,
            citations=["C1", "B1"],
        )
        self.fallback_message = fallback_message
        self.native_count = 0
        self.final_count = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        self.native_count += 1
        calls = self.native_calls.pop(0) if self.native_calls else []
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, response_model, **kwargs):
        if response_model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(
                    intent="direct",
                    message=self.fallback_message,
                ),
                usage=TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
            )
        self.final_count += 1
        return SimpleNamespace(
            data=self.answer,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )


class FakeCheckpointRAG:
    def __init__(self) -> None:
        self.settings = make_settings()
        self.chunks = [make_chunk()]
        self.queries: list[str] = []

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=self.chunks,
            scores={chunk.chunk_id: 0.9 for chunk in self.chunks},
            token_usage={"query_embedding": 4},
            token_usage_available={"query_embedding": True},
            retrieval_details={"rerank_status": "not_used"},
            latencies_ms={"retrieval_ms": 1.0},
        )


def make_deps(
    llm: Any,
    *,
    user: UserContext | None = None,
    rag: FakeCheckpointRAG | None = None,
) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,
        rag_pipeline=rag or FakeCheckpointRAG(),  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=user
        or UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        top_k=5,
        current_date=date(2026, 12, 16),
    )


def test_agentic_graph_reuses_runtime_context_without_cross_user_leak() -> None:
    graph = build_agentic_graph()
    llm_a = FakeCheckpointLLM(fallback_message="用户A答案")
    llm_b = FakeCheckpointLLM(fallback_message="用户B答案")
    deps_a = make_deps(
        llm_a,
        user=UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    deps_b = make_deps(
        llm_b,
        user=UserContext(
            employee_id="E0018",
            role=Role.EMPLOYEE,
            department=DepartmentId.FINANCE,
        ),
    )
    out_a = graph.invoke(
        _initial_agentic_state("你好", deps_a),
        context=AgenticRuntimeContext(deps=deps_a),
    )
    out_b = graph.invoke(
        _initial_agentic_state("你好", deps_b),
        context=deps_b,
    )
    assert out_a["answer"] == "用户A答案"
    assert out_b["answer"] == "用户B答案"
    assert llm_a.native_count == 1
    assert llm_b.native_count == 1
    assert "llm_client" not in out_a
    assert "db_client" not in out_a
    assert "rag_pipeline" not in out_a


def test_agentic_state_roundtrip_with_in_memory_checkpointer(monkeypatch) -> None:
    search_call = ToolCall(
        id="c1",
        name=ToolName.SEARCH_KNOWLEDGE.value,
        arguments={"query": "北京住宿标准"},
    )
    profile_call = ToolCall(
        id="c2",
        name=ToolName.GET_EMPLOYEE_PROFILE.value,
        arguments={},
    )
    llm = FakeCheckpointLLM(native_calls=[[search_call, profile_call], []])
    rag = FakeCheckpointRAG()
    monkeypatch.setattr(
        "enterpriseagent.agent.agentic._execute_business_tool",
        lambda *args: {
            "employee_id": "E0002",
            "full_name": "文辉",
            "job_level": "P5",
            "department": "hr",
            "role": "employee",
        },
    )
    saver = create_memory_checkpointer()
    assert isinstance(saver, InMemorySaver)
    result = run_agentic(
        "我的北京住宿标准是多少？",
        make_deps(llm, rag=rag),
        checkpointer=saver,
        thread_id="thread-serde-1",
    )
    assert result.status == AgentStatus.SUCCESS
    assert result.citations and result.business_sources

    config = {"configurable": {"thread_id": "thread-serde-1"}}
    compiled = build_agentic_graph(checkpointer=saver)
    snapshot = compiled.get_state(config)
    values = snapshot.values
    assert isinstance(values["messages"][0], ChatMessage)
    assistant_calls = [
        call
        for message in values["messages"]
        for call in (message.tool_calls or [])
    ]
    assert assistant_calls and isinstance(assistant_calls[0], ToolCall)
    assert isinstance(values["knowledge_evidence"][0], Chunk)
    assert values["knowledge_evidence"][0] == rag.chunks[0]
    assert isinstance(values["citations"][0], type(result.citations[0]))
    assert values["citations"][0] == result.citations[0]
    assert isinstance(values["business_sources"][0], BusinessEvidenceRef)
    assert values["business_sources"][0] == result.business_sources[0]
    assert values["status"] == AgentStatus.SUCCESS
    assert values["iteration_count"] == 2
    assert values["executed_tool_call_count"] == 2
    assert values["tool_call_count"] == 2
    assert values["token_usage"]["agent_decide_total"] == 10
    assert values["token_usage"]["agent_answer_total"] == 7
    for runtime_key in ("deps", "llm_client", "rag_pipeline", "db_client"):
        assert runtime_key not in values

    # 新的 Compiled Graph 使用同一 Checkpointer 仍可读取完整状态
    restored = build_agentic_graph(checkpointer=saver).get_state(config)
    assert restored.values["answer"] == result.answer
    assert restored.values["citations"][0] == result.citations[0]
    assert restored.values["token_usage"] == values["token_usage"]


def test_run_agentic_requires_thread_id_when_checkpointer_given() -> None:
    llm = FakeCheckpointLLM(fallback_message="直接回答")
    with pytest.raises(ValueError):
        run_agentic(
            "你好",
            make_deps(llm),
            checkpointer=create_memory_checkpointer(),
        )


def test_checkpointer_serializer_allowlist_covers_state_types() -> None:
    serializer = build_agentic_serializer()
    allowed = {
        f"{module}.{name}"
        for module, name in AGENTIC_STATE_ALLOWED_MSGPACK_MODULES
    }
    for item in (
        "enterpriseagent.schemas.llm.ChatMessage",
        "enterpriseagent.schemas.llm.ToolCall",
        "enterpriseagent.schemas.chunk.Chunk",
        "enterpriseagent.rag.schemas.CitationRef",
        "enterpriseagent.schemas.agent.BusinessEvidenceRef",
        "enterpriseagent.schemas.agent.AgentStatus",
    ):
        assert item in allowed
    payload = serializer.dumps_typed(
        ChatMessage(
            role=ChatRole.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="c1", name="get_leave_balance", arguments={})],
        )
    )
    restored = serializer.loads_typed(payload)
    assert isinstance(restored, ChatMessage)
    assert isinstance(restored.tool_calls[0], ToolCall)


def test_open_agent_checkpointer_none_and_memory() -> None:
    none_resource = open_agent_checkpointer(make_settings())
    assert none_resource.backend == "none"
    assert none_resource.saver is None
    none_resource.close()
    assert none_resource.closed is True

    memory_resource = open_agent_checkpointer(
        make_settings(agent_checkpoint_backend="memory")
    )
    assert memory_resource.backend == "memory"
    assert isinstance(memory_resource.saver, InMemorySaver)
    memory_resource.close()
    assert memory_resource.closed is True


def test_postgres_checkpointer_lifecycle_and_explicit_initialization(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakePool:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    settings = make_settings(
        agent_checkpoint_backend="postgres",
        postgres_dsn="postgresql://user:pass@localhost:5432/enterpriseagent",
        postgres_pool_min_size=2,
        postgres_pool_max_size=5,
    )
    resource = open_agent_checkpointer(
        settings,
        pool_factory=lambda **kwargs: FakePool(**kwargs),
    )
    assert resource.backend == "postgres"
    assert isinstance(resource.saver, PostgresSaver)
    assert resource.pool is not None
    assert calls == [
        {
            "conninfo": "postgresql://user:pass@localhost:5432/enterpriseagent",
            "min_size": 2,
            "max_size": 5,
            "open": True,
        }
    ]
    setup_called = 0

    def fake_setup() -> None:
        nonlocal setup_called
        setup_called += 1

    monkeypatch.setattr(resource.saver, "setup", fake_setup)
    initialize_checkpointer(resource)
    assert setup_called == 1
    resource.close()
    assert resource.pool is None
    assert resource.closed is True
    resource.close()
    assert setup_called == 1

    with pytest.raises(CheckpointerConfigurationError):
        open_agent_checkpointer(
            make_settings(agent_checkpoint_backend="postgres")
        )
    with pytest.raises(CheckpointerConfigurationError):
        initialize_checkpointer(
            CheckpointerResource(backend="memory", saver=InMemorySaver())
        )


def test_build_resources_manages_memory_checkpointer_lifecycle() -> None:
    resources = build_resources(
        make_settings(agent_checkpoint_backend="memory")
    )
    try:
        assert resources.checkpointer is not None
        assert resources.checkpointer.backend == "memory"
        assert isinstance(resources.checkpointer.saver, InMemorySaver)
    finally:
        resources.close()
    assert resources.checkpointer.closed is True
