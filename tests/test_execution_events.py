"""P6.2 请求级实时执行事件测试（全部使用 Fake，不调用真实外部服务）。"""

from __future__ import annotations

import threading
from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from enterpriseagent.agent import (
    AgentDependencies,
    run_adaptive,
    run_agent,
    run_agentic,
)
from enterpriseagent.agent.router import AdaptiveRouteDecision, RouteName, RouteOutcome
from enterpriseagent.agent.verifier import (
    EvidenceVerifier,
    EvidenceVerifierOutput,
    VerifierVerdict,
)
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.service import ApiService, InfrastructureError
from enterpriseagent.config import Settings
from enterpriseagent.events import (
    EventSink,
    EventType,
    ExecutionEvent,
    emit_event,
    event_types,
    sanitize_payload_for_test,
)
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import BM25Retriever
from enterpriseagent.rag.retrieval.embedding import EmbeddingBatch
from enterpriseagent.rag.retrieval.hybrid import HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import DenseHit
from enterpriseagent.rag.retrieval.rerank import RerankHit, RerankResult
from enterpriseagent.rag.schemas import GroundedAnswer
from enterpriseagent.request_control import (
    RequestCancelledError,
    RequestControl,
    RequestDeadlineExceededError,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import (
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)
from enterpriseagent.tools.business import UserContext


def make_settings(**updates: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "final_top_k": 5,
        "dense_top_k": 5,
        "bm25_top_k": 5,
        "fused_top_k": 5,
        "rag_max_context_chars": 6000,
    }
    data.update(updates)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_chunk() -> Chunk:
    content = "北京中高级员工住宿标准为 550 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000009001",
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


class FakeEmbedder:
    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        _ = texts, kind
        return EmbeddingBatch(
            matrix=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            tokens=3,
            latency_ms=1.0,
        )


class FakeStore:
    def __init__(self, chunk: Chunk) -> None:
        self.chunk = chunk
        self.calls = 0

    def search(self, *args: Any, **kwargs: Any) -> list[DenseHit]:
        _ = args, kwargs
        self.calls += 1
        return [DenseHit(chunk=self.chunk, score=0.9)]


class FakeReranker:
    def __init__(self, chunk: Chunk, sink: EventSink | None = None) -> None:
        self.chunk = chunk
        self.sink = sink
        self.events_at_call: list[str] = []

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        chunk_ids: list[str],
        top_n: int,
    ) -> RerankResult:
        _ = query, documents, chunk_ids, top_n
        if self.sink is not None:
            self.events_at_call = event_types(self.sink)
        return RerankResult(
            status="success",
            hits=[
                RerankHit(
                    chunk_id=self.chunk.chunk_id,
                    score=0.95,
                    source_index=0,
                )
            ],
            token_usage={"total": 7},
            attempts=1,
        )


class FakeAnswerLLM:
    def __init__(self, sink: EventSink | None = None) -> None:
        self.sink = sink
        self.events_at_call: list[str] = []
        self.calls = 0

    def structured_chat(
        self,
        messages: Any,
        response_model: Any,
        **kwargs: Any,
    ) -> Any:
        _ = messages, response_model, kwargs
        self.calls += 1
        if self.sink is not None:
            self.events_at_call = event_types(self.sink)
        return SimpleNamespace(
            data=GroundedAnswer(
                answer="北京中高级员工住宿标准为 550 元/晚 [C1]。",
                answerable=True,
                citations=["C1"],
            ),
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def make_rag_pipeline(
    *,
    sink: EventSink | None = None,
    answer_llm: Any | None = None,
    reranker: FakeReranker | None = None,
) -> tuple[NaiveRAGPipeline, FakeReranker, FakeAnswerLLM]:
    chunk = make_chunk()
    reranker_obj = reranker or FakeReranker(chunk, sink)
    llm = answer_llm or FakeAnswerLLM(sink)
    hybrid = HybridRetriever(
        store=FakeStore(chunk),  # type: ignore[arg-type]
        bm25_by_strategy={
            ChunkStrategy.MARKDOWN_STRUCTURE: BM25Retriever([chunk])
        },
        settings=make_settings(),
        reranker=reranker_obj,  # type: ignore[arg-type]
    )
    pipeline = NaiveRAGPipeline(
        settings=make_settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore(chunk),  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
        hybrid_retriever=hybrid,
    )
    return pipeline, reranker_obj, llm


def test_event_sink_sequence_payload_whitelist_and_single_terminal() -> None:
    clock_value = [0.0]
    wall_value = [1000.0]
    sink = EventSink(
        "req-1",
        clock=lambda: clock_value[0],
        wall_clock=lambda: wall_value[0],
    )

    clock_value[0] = 2.5
    started = sink.emit(
        EventType.STARTED,
        {"mode": "efficient", "prompt": "SECRET_PROMPT"},
    )
    assert started is not None
    assert started.sequence == 1
    assert started.request_id == "req-1"
    assert started.event_type is EventType.STARTED
    assert started.timestamp == pytest.approx(1000.0)
    assert started.elapsed_ms == pytest.approx(2500.0)
    assert started.payload == {"mode": "efficient"}
    assert sink.emit(EventType.STARTED, {"mode": "second"}) is None

    tool = sink.emit(
        EventType.TOOL_STARTED,
        {
            "tool_name": "get_leave_balance",
            "raw_result": {"secret": "TOP_SECRET"},
            "prompt": "SECRET_PROMPT",
        },
    )
    assert tool is not None
    assert tool.sequence == 2
    assert tool.payload == {"tool_name": "get_leave_balance"}

    final = sink.emit(
        EventType.FINAL,
        {
            "status": "success",
            "answer": "脱敏答案",
            "tool_result": "TOP_SECRET",
            "business_evidence": "TOP_SECRET",
            "route_reason": "TOP_SECRET",
        },
    )
    assert final is not None
    assert final.sequence == 3
    assert final.payload == {"status": "success", "answer": "脱敏答案"}
    assert sink.terminal_emitted is True
    assert sink.emit(EventType.ERROR, {"category": "late"}) is None
    assert event_types(sink) == ["started", "tool_started", "final"]

    error_payload = sanitize_payload_for_test(
        EventType.ERROR,
        {"category": "execution_failed", "message": "SECRET", "stack": "trace"},
    )
    assert error_payload == {"category": "execution_failed"}


class FailingSink:
    def emit(self, event_type: Any, payload: Any = None) -> Any:
        _ = event_type, payload
        raise RuntimeError("SECRET_SINK_FAILURE")


def test_event_sink_exception_isolation_and_concurrent_request_isolation() -> None:
    assert emit_event(FailingSink(), EventType.STARTED, {"mode": "x"}) is None

    sink_a = EventSink("req-a")
    sink_b = EventSink("req-b")
    barrier = threading.Barrier(2)

    def worker(sink: EventSink) -> None:
        barrier.wait()
        for index in range(10):
            sink.emit(EventType.TOOL_STARTED, {"tool_name": f"tool-{index}"})
        sink.emit(EventType.FINAL, {"status": "success", "answer": "ok"})

    threads = [
        threading.Thread(target=worker, args=(sink_a,)),
        threading.Thread(target=worker, args=(sink_b,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for sink, request_id in ((sink_a, "req-a"), (sink_b, "req-b")):
        events = sink.events
        assert [event.sequence for event in events] == list(range(1, 12))
        assert all(event.request_id == request_id for event in events)
        assert events[-1].event_type is EventType.FINAL
        assert sum(
            1
            for event in events
            if event.event_type
            in {
                EventType.FINAL,
                EventType.ERROR,
                EventType.CANCELLED,
                EventType.DEADLINE_EXCEEDED,
            }
        ) == 1


def test_rag_pipeline_events_follow_real_execution_order() -> None:
    sink = EventSink("req-rag")
    pipeline, reranker, llm = make_rag_pipeline(sink=sink)

    result = pipeline.answer(
        "北京中高级员工住宿标准是多少？",
        Role.EMPLOYEE,
        mode="advanced",
        event_sink=sink,
    )

    assert result.status == "success"
    assert event_types(sink) == [
        "retrieval_started",
        "rerank_started",
        "rerank_finished",
        "retrieval_finished",
        "answer_started",
    ]
    assert "rerank_started" in reranker.events_at_call
    assert "rerank_finished" not in reranker.events_at_call
    assert "answer_started" in llm.events_at_call
    assert "retrieval_finished" in llm.events_at_call
    serialized = sink.model_dump_json() if hasattr(sink, "model_dump_json") else str(
        [event.model_dump(mode="json") for event in sink.events]
    )
    assert "北京中高级员工" not in serialized
    assert "chunk_id" not in serialized


class FakeAgenticLLM:
    def __init__(self, sink: EventSink) -> None:
        self.sink = sink
        self.native_calls = 0
        self.structured_calls = 0
        self.events_at_answer: list[str] = []

    def chat_with_tools(
        self,
        messages: Any,
        tools: Any,
        **kwargs: Any,
    ) -> ToolCallResponse:
        _ = messages, tools, kwargs
        self.native_calls += 1
        if self.native_calls == 1:
            return ToolCallResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_knowledge",
                        arguments={"query": "北京住宿标准"},
                    )
                ],
                model="fake",
                usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
                latency_ms=1.0,
                finish_reason="tool_calls",
            )
        return ToolCallResponse(
            content="",
            tool_calls=[],
            model="fake",
            usage=TokenUsage(prompt_tokens=5, completion_tokens=1, total_tokens=6),
            latency_ms=1.0,
            finish_reason="stop",
        )

    def structured_chat(
        self,
        messages: Any,
        response_model: Any,
        **kwargs: Any,
    ) -> Any:
        _ = messages, response_model, kwargs
        self.structured_calls += 1
        self.events_at_answer = event_types(self.sink)
        return SimpleNamespace(
            data=GroundedAnswer(
                answer="北京中高级员工住宿标准为 550 元/晚 [C1]。",
                answerable=True,
                citations=["C1"],
            ),
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class FakeDB:
    def fetch_one(self, query: str, params: Any = None) -> Any:
        _ = query, params
        return None


def test_agentic_full_task_event_sequence_and_real_timing() -> None:
    sink = EventSink("req-agentic")
    pipeline, reranker, _ = make_rag_pipeline(sink=sink)
    llm = FakeAgenticLLM(sink)
    deps = AgentDependencies(
        llm_client=llm,  # type: ignore[arg-type]
        rag_pipeline=pipeline,
        db_client=FakeDB(),  # type: ignore[arg-type]
        user_context=USER,
        event_sink=sink,
    )

    result = run_agentic("北京中高级员工住宿标准是多少？", deps, event_sink=sink)

    assert result.status == AgentStatus.SUCCESS
    assert event_types(sink) == [
        "started",
        "node_started",
        "node_finished",
        "node_started",
        "tool_started",
        "retrieval_started",
        "rerank_started",
        "rerank_finished",
        "retrieval_finished",
        "tool_finished",
        "node_finished",
        "node_started",
        "node_finished",
        "node_started",
        "answer_started",
        "node_finished",
    ]
    assert "answer_started" in llm.events_at_answer
    assert "retrieval_finished" in llm.events_at_answer
    assert "rerank_started" in reranker.events_at_call
    node_finished = [
        event
        for event in sink.events
        if event.event_type is EventType.NODE_FINISHED
    ]
    assert [event.payload["node"] for event in node_finished] == [
        "decide",
        "execute_tools",
        "decide",
        "respond",
    ]
    assert node_finished[-1].payload["status"] == "success"


class FakeSingleLLM:
    def chat_with_tools(
        self,
        messages: Any,
        tools: Any,
        **kwargs: Any,
    ) -> ToolCallResponse:
        _ = messages, tools, kwargs
        return ToolCallResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="get_leave_balance",
                    arguments={"year": 2026},
                )
            ],
            model="fake",
            usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            latency_ms=1.0,
            finish_reason="tool_calls",
        )


class LeaveDB:
    def fetch_one(self, query: str, params: Any = None) -> Any:
        _ = query, params
        return {
            "employee_id": "E0002",
            "year": 2026,
            "total_days": 10,
            "used_days": 2,
            "remaining_days": 8,
        }


def test_single_agent_emits_node_and_tool_events() -> None:
    sink = EventSink("req-single")
    deps = AgentDependencies(
        llm_client=FakeSingleLLM(),  # type: ignore[arg-type]
        rag_pipeline=make_rag_pipeline()[0],
        db_client=LeaveDB(),  # type: ignore[arg-type]
        user_context=USER,
        event_sink=sink,
    )
    result = run_agent("我的2026年年假余额", deps, event_sink=sink)
    assert result.status == AgentStatus.SUCCESS
    types = event_types(sink)
    assert types[0] == "started"
    assert "node_started" in types and "node_finished" in types
    assert "tool_started" in types and "tool_finished" in types
    started_tool = next(
        event for event in sink.events if event.event_type is EventType.TOOL_STARTED
    )
    finished_tool = next(
        event for event in sink.events if event.event_type is EventType.TOOL_FINISHED
    )
    assert started_tool.payload == {"tool_name": "get_leave_balance"}
    assert finished_tool.payload["status"] == "success"


class RecordingAdaptiveRouter:
    def __init__(self, sink: EventSink) -> None:
        self.sink = sink
        self.events_at_call: list[str] = []

    def classify(self, *, question: str, user: UserContext, history: Any = None) -> RouteOutcome:
        _ = question, user, history
        self.events_at_call = event_types(self.sink)
        return RouteOutcome(
            decision=AdaptiveRouteDecision(
                route=RouteName.KNOWLEDGE,
                reason="纯制度知识问答",
            ),
            usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            latency_ms=2.0,
            calls=1,
        )


class FakeVerifierLLM:
    def __init__(self, sink: EventSink) -> None:
        self.sink = sink
        self.events_at_call: list[str] = []
        self.calls = 0

    def structured_chat(
        self,
        messages: Any,
        response_model: Any,
        **kwargs: Any,
    ) -> Any:
        _ = messages, kwargs
        self.calls += 1
        self.events_at_call = event_types(self.sink)
        assert response_model is EvidenceVerifierOutput
        return SimpleNamespace(
            data=EvidenceVerifierOutput(verdict=VerifierVerdict.PASS),
            usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
        )


def test_adaptive_route_and_verifier_events_with_real_timing() -> None:
    sink = EventSink("req-adaptive")
    pipeline, _, _ = make_rag_pipeline(sink=sink)
    verifier_llm = FakeVerifierLLM(sink)
    router = RecordingAdaptiveRouter(sink)
    deps = AgentDependencies(
        llm_client=verifier_llm,  # type: ignore[arg-type]
        rag_pipeline=pipeline,
        db_client=FakeDB(),  # type: ignore[arg-type]
        user_context=USER,
        event_sink=sink,
    )

    result = run_adaptive(
        "北京中高级员工住宿标准是多少？",
        deps,
        router=router,  # type: ignore[arg-type]
        knowledge_mode="advanced",
        enable_evidence_verifier=True,
        event_sink=sink,
    )

    assert result.status == AgentStatus.SUCCESS
    assert event_types(sink) == [
        "started",
        "route_started",
        "route_finished",
        "retrieval_started",
        "rerank_started",
        "rerank_finished",
        "retrieval_finished",
        "answer_started",
        "verification_started",
        "verification_finished",
    ]
    assert "route_started" in router.events_at_call
    assert "route_finished" not in router.events_at_call
    assert "verification_started" in verifier_llm.events_at_call
    assert "verification_finished" not in verifier_llm.events_at_call
    assert verifier_llm.calls == 1


def test_verifier_cancel_emits_finished_before_raising() -> None:
    sink = EventSink("req-verifier-cancel")
    control = RequestControl(10.0)

    class CancellingVerifierLLM:
        def structured_chat(self, messages: Any, response_model: Any, **kwargs: Any) -> Any:
            _ = messages, response_model, kwargs
            control.cancel()
            raise RequestCancelledError("cancelled")

    result = AgentResult(
        status=AgentStatus.SUCCESS,
        question="问题",
        intent=AgentIntent.AGENTIC,
        answer="答案",
    )
    with pytest.raises(RequestCancelledError):
        EvidenceVerifier(CancellingVerifierLLM()).verify(  # type: ignore[arg-type]
            "问题",
            USER,
            result,
            request_control=control,
            event_sink=sink,
        )
    assert event_types(sink) == [
        "verification_started",
        "verification_finished",
    ]
    assert sink.events[-1].payload["status"] == "cancelled"


class TrackingDB:
    def __enter__(self) -> Any:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


def make_service(*, run_adaptive_fn: Any) -> ApiService:
    settings = make_settings()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
        session_repository=None,
        execution_repository=None,
        checkpointer=None,
        execution_node_hook=None,
    )
    return ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=TrackingDB,
        identity_loader=lambda _db, employee_id: UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        run_adaptive_fn=run_adaptive_fn,
    )


def test_service_final_event_uses_sanitized_api_response() -> None:
    sink = EventSink("req-final")
    result = AgentResult(
        status=AgentStatus.SUCCESS,
        question="问题",
        intent=AgentIntent.AGENTIC,
        answer="脱敏答案",
        tool_result={"secret": "TOP_SECRET_TOOL_RESULT"},
        business_evidence=[{"result": {"secret": "TOP_SECRET_BUSINESS"}}],
        route_reason="TOP_SECRET_ROUTE_REASON",
        execution_trace=[{"node": "x", "result": "TOP_SECRET_TRACE"}],
    )
    service = make_service(
        run_adaptive_fn=lambda question, deps, **kwargs: result
    )
    returned = service.chat(
        "问题",
        "efficient",
        "E0002",
        "req-final",
        event_sink=sink,
    )
    assert returned.status == AgentStatus.SUCCESS
    types = event_types(sink)
    assert types[0] == "started"
    assert types[-1] == "final"
    assert sum(
        1
        for event in sink.events
        if event.event_type
        in {
            EventType.FINAL,
            EventType.ERROR,
            EventType.CANCELLED,
            EventType.DEADLINE_EXCEEDED,
        }
    ) == 1
    final_payload = sink.events[-1].payload
    assert final_payload["status"] == "success"
    assert final_payload["answer"] == "脱敏答案"
    for forbidden in (
        "tool_result",
        "business_evidence",
        "execution_trace",
        "route_reason",
    ):
        assert forbidden not in final_payload
    serialized = str(final_payload)
    assert "TOP_SECRET" not in serialized


@pytest.mark.parametrize(
    ("error", "expected_terminal"),
    [
        (RequestCancelledError("cancelled"), "cancelled"),
        (RequestDeadlineExceededError("deadline"), "deadline_exceeded"),
    ],
)
def test_service_control_abort_emits_single_terminal_event(
    error: Exception,
    expected_terminal: str,
) -> None:
    sink = EventSink("req-control")

    def failing(question: str, deps: AgentDependencies, **kwargs: Any) -> AgentResult:
        _ = question, deps, kwargs
        raise error

    service = make_service(run_adaptive_fn=failing)
    result = service.chat(
        "问题",
        "efficient",
        "E0002",
        "req-control",
        event_sink=sink,
    )
    assert result.status in {
        AgentStatus.CANCELLED,
        AgentStatus.DEADLINE_EXCEEDED,
    }
    types = event_types(sink)
    assert types[-1] == expected_terminal
    assert types.count(expected_terminal) == 1
    assert "final" not in types
    assert sum(
        1
        for event in sink.events
        if event.event_type
        in {
            EventType.FINAL,
            EventType.ERROR,
            EventType.CANCELLED,
            EventType.DEADLINE_EXCEEDED,
        }
    ) == 1


def test_service_error_event_is_sanitized() -> None:
    sink = EventSink("req-error")

    def failing(question: str, deps: AgentDependencies, **kwargs: Any) -> AgentResult:
        _ = question, deps, kwargs
        raise RuntimeError("SECRET_INTERNAL_FAILURE")

    service = make_service(run_adaptive_fn=failing)
    with pytest.raises(InfrastructureError):
        service.chat(
            "问题",
            "efficient",
            "E0002",
            "req-error",
            event_sink=sink,
        )
    assert event_types(sink) == ["started", "error"]
    assert sink.events[-1].payload == {"category": "execution_failed"}
    assert "SECRET_INTERNAL_FAILURE" not in sink.events[-1].model_dump_json()


def test_service_business_survives_failing_event_sink() -> None:
    result = AgentResult(
        status=AgentStatus.SUCCESS,
        question="问题",
        intent=AgentIntent.AGENTIC,
        answer="答案",
    )
    service = make_service(
        run_adaptive_fn=lambda question, deps, **kwargs: result
    )
    returned = service.chat(
        "问题",
        "efficient",
        "E0002",
        "req-failing-sink",
        event_sink=FailingSink(),  # type: ignore[arg-type]
    )
    assert returned.status == AgentStatus.SUCCESS
    assert returned.answer == "答案"


class RouteCaptureService:
    def __init__(self) -> None:
        self.event_sink: EventSink | None = None

    def chat(
        self,
        question: str,
        mode: str,
        employee_id: str,
        request_id: str,
        *,
        event_sink: EventSink | None = None,
    ) -> AgentResult:
        _ = question, mode, employee_id, request_id
        self.event_sink = event_sink
        return AgentResult(
            status=AgentStatus.SUCCESS,
            question="问题",
            intent=AgentIntent.AGENTIC,
            answer="路由答案",
        )


def test_chat_route_creates_request_event_sink_and_final() -> None:
    settings = make_settings()
    service = RouteCaptureService()
    app = create_app(
        settings=settings,
        auth_config=ApiAuthConfig({"token-e0002": "E0002"}),
        service=service,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert service.event_sink is not None
    assert service.event_sink.request_id == response.headers["X-Request-ID"]
    assert event_types(service.event_sink)[-1] == "final"
    final_event = service.event_sink.events[-1]
    assert isinstance(final_event, ExecutionEvent)
    assert final_event.payload["status"] == "success"
    assert final_event.payload["answer"] == "路由答案"
    assert "TOP_SECRET" not in final_event.model_dump_json()
