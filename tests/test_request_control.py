"""P6.1B 请求总超时与协作式取消测试（全部使用 Fake，不调用真实外部服务）。"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any, Self

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from enterpriseagent.agent import (
    AgentDependencies,
    run_adaptive,
    run_agent,
    run_agentic,
)
from enterpriseagent.agent.execution_repository import InMemoryExecutionRepository
from enterpriseagent.agent.router import AdaptiveRouter
from enterpriseagent.agent.verifier import EvidenceVerifier
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.request_execution import (
    build_request_control,
    run_in_threadpool_with_control,
)
from enterpriseagent.api.service import ApiService
from enterpriseagent.config import Settings
from enterpriseagent.db.client import MySQLClient
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.embedding import (
    DashScopeEmbedder,
    EmbeddingBatch,
)
from enterpriseagent.rag.retrieval.rerank import DashScopeReranker
from enterpriseagent.request_control import (
    RequestCancelledError,
    RequestControl,
    RequestDeadlineExceededError,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.llm import TokenUsage, ToolCall, ToolCallResponse
from enterpriseagent.tools.business import UserContext


def make_settings(**updates: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "final_top_k": 5,
        "dashscope_api_key": "fake-dashscope",
        "dashscope_base_url": "https://dashscope.aliyuncs.com/api/v1",
        "rerank_model": "qwen3-rerank",
        "rerank_max_retries": 2,
    }
    data.update(updates)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_result(answer: str = "ok") -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question="问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        latencies_ms={"total_ms": 1.0},
    )


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_request_control_deadline_cancel_and_timeout_for() -> None:
    clock = FakeClock()
    control = RequestControl(10.0, clock=clock)
    assert control.remaining_seconds() == pytest.approx(10.0)
    assert control.timeout_for(30.0) == pytest.approx(10.0)

    clock.now = 6.0
    assert control.remaining_seconds() == pytest.approx(4.0)
    assert control.timeout_for(30.0) == pytest.approx(4.0)

    clock.now = 10.0
    assert control.remaining_seconds() == 0.0
    with pytest.raises(RequestDeadlineExceededError):
        control.check()

    cancelled = RequestControl(10.0, clock=clock)
    cancelled.cancel()
    assert cancelled.cancelled is True
    assert cancelled.is_cancelled() is True
    with pytest.raises(RequestCancelledError):
        cancelled.check()

    with pytest.raises(ValueError):
        RequestControl(0.0)
    with pytest.raises(TypeError):
        RequestControl(True)  # type: ignore[arg-type]


def test_request_control_wait_wakes_on_cancel() -> None:
    control = RequestControl(10.0)
    timer = threading.Timer(0.01, control.cancel)
    timer.start()
    try:
        with pytest.raises(RequestCancelledError):
            control.wait(5.0)
    finally:
        timer.cancel()


def test_request_control_wait_does_not_sleep_past_deadline() -> None:
    control = RequestControl(0.02)
    started = time.monotonic()
    with pytest.raises(RequestDeadlineExceededError):
        control.wait(5.0)
    assert time.monotonic() - started < 1.0


class FakeCompletions:
    def __init__(self, response: Any = None, *, on_create: Any = None) -> None:
        self.response = response
        self.on_create = on_create
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.on_create is not None:
            self.on_create()
        return self.response


class FakeOpenAIClient:
    def __init__(self, response: Any = None, *, on_create: Any = None) -> None:
        self.completions = FakeCompletions(response, on_create=on_create)
        self.chat = SimpleNamespace(completions=self.completions)
        self.max_retries = 2
        self.with_options_calls: list[dict[str, Any]] = []

    def with_options(self, **kwargs: Any) -> Any:
        self.with_options_calls.append(kwargs)
        return SimpleNamespace(
            chat=self.chat,
            max_retries=kwargs.get("max_retries", self.max_retries),
        )


def make_llm_response() -> SimpleNamespace:
    return SimpleNamespace(
        model="fake-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=3,
            completion_tokens=1,
            total_tokens=4,
        ),
    )


def test_llm_client_uses_remaining_timeout_and_disables_sdk_retries() -> None:
    clock = FakeClock()
    control = RequestControl(10.0, clock=clock)
    fake = FakeOpenAIClient(make_llm_response())
    client = LLMClient(settings=make_settings(llm_timeout=60.0), client=fake)

    result = client.chat(
        [{"role": "user", "content": "hello"}],
        request_control=control,
    )

    assert result.content == "ok"
    assert fake.with_options_calls == [{"max_retries": 0}]
    assert fake.max_retries == 2
    assert fake.completions.calls[0]["timeout"] == pytest.approx(10.0)


def test_llm_client_stops_calls_after_cancel_or_deadline() -> None:
    clock = FakeClock()
    expired = RequestControl(1.0, clock=clock)
    clock.now = 2.0
    fake = FakeOpenAIClient(make_llm_response())
    client = LLMClient(settings=make_settings(), client=fake)
    with pytest.raises(RequestDeadlineExceededError):
        client.chat([{"role": "user", "content": "hello"}], request_control=expired)
    assert fake.completions.calls == []

    cancelled = RequestControl(10.0, clock=clock)
    cancelled.cancel()
    with pytest.raises(RequestCancelledError):
        client.structured_chat(
            [{"role": "user", "content": "hello"}],
            type(
                "Answer",
                (),
                {"model_json_schema": staticmethod(lambda: {"type": "object"})},
            ),
            request_control=cancelled,
        )
    assert fake.completions.calls == []


def test_llm_client_cancel_during_call_is_not_swallowed() -> None:
    control = RequestControl(10.0)

    def cancel_during_call() -> None:
        control.cancel()

    fake = FakeOpenAIClient(
        make_llm_response(),
        on_create=cancel_during_call,
    )
    client = LLMClient(settings=make_settings(), client=fake)
    with pytest.raises(RequestCancelledError):
        client.chat(
            [{"role": "user", "content": "hello"}],
            request_control=control,
        )


class FakeHTTPClient:
    def __init__(
        self,
        *,
        response: httpx.Response | None = None,
        error: Exception | None = None,
        on_post: Any = None,
    ) -> None:
        self.response = response
        self.error = error
        self.on_post = on_post
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        _ = url
        self.calls.append(kwargs)
        if self.on_post is not None:
            self.on_post()
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def test_embedding_retry_stops_at_deadline() -> None:
    request = httpx.Request("POST", "https://dashscope.aliyuncs.com/api/v1/embed")
    response = httpx.Response(500, request=request)
    fake = FakeHTTPClient(response=response)
    embedder = DashScopeEmbedder(
        fake,  # type: ignore[arg-type]
        base_url="https://dashscope.aliyuncs.com/api/v1",
        api_key="fake",
        dimension=1024,
        timeout=10.0,
        max_retries=2,
    )
    control = RequestControl(0.02)
    with pytest.raises(RequestDeadlineExceededError):
        embedder.encode(["hello"], "query", request_control=control)
    assert len(fake.calls) == 1
    assert fake.calls[0]["timeout"] <= 0.02


def test_reranker_cancel_during_call_raises_instead_of_fallback() -> None:
    control = RequestControl(10.0)

    def cancel_during_post() -> None:
        control.cancel()

    request = httpx.Request("POST", "https://dashscope.aliyuncs.com/api/v1/rerank")
    response = httpx.Response(
        200,
        request=request,
        json={
            "output": {"results": [{"index": 0, "relevance_score": 0.9}]},
            "usage": {"total_tokens": 1},
        },
    )
    fake = FakeHTTPClient(response=response, on_post=cancel_during_post)
    reranker = DashScopeReranker(
        fake,  # type: ignore[arg-type]
        make_settings(),
    )
    with pytest.raises(RequestCancelledError):
        reranker.rerank(
            "query",
            ["doc"],
            chunk_ids=["chunk-1"],
            top_n=1,
            request_control=control,
        )


class FakeEmbedder:
    def __init__(self, control: RequestControl | None = None) -> None:
        self.control = control
        self.calls = 0

    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        _ = texts, kind
        self.calls += 1
        if self.control is not None:
            self.control.cancel()
        return EmbeddingBatch(
            matrix=np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"),
            tokens=1,
            latency_ms=1.0,
        )


class RecordingStore:
    def __init__(self) -> None:
        self.calls = 0

    def search(self, *args: Any, **kwargs: Any) -> list[Any]:
        _ = args, kwargs
        self.calls += 1
        return []


def test_rag_stops_after_cancel_and_does_not_call_store_or_llm() -> None:
    control = RequestControl(10.0)
    store = RecordingStore()
    pipeline = NaiveRAGPipeline(
        settings=make_settings(),
        embedder=FakeEmbedder(control),  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        llm_client=object(),  # type: ignore[arg-type]
    )
    with pytest.raises(RequestCancelledError):
        pipeline.retrieve("问题", Role.EMPLOYEE, request_control=control)
    assert store.calls == 0


class RaisingRouterLLM:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def structured_chat(self, messages: Any, response_model: Any, **kwargs: Any) -> Any:
        _ = messages, response_model, kwargs
        self.calls += 1
        raise self.error


def test_router_control_error_is_not_swallowed_by_fallback() -> None:
    llm = RaisingRouterLLM(RequestCancelledError("cancelled"))
    with pytest.raises(RequestCancelledError):
        AdaptiveRouter(llm).classify(  # type: ignore[arg-type]
            question="问题",
            user=USER,
        )
    assert llm.calls == 1

    clock = FakeClock()
    control = RequestControl(1.0, clock=clock)
    clock.now = 2.0
    llm2 = RaisingRouterLLM(RuntimeError("should not be called"))
    with pytest.raises(RequestDeadlineExceededError):
        AdaptiveRouter(llm2).classify(  # type: ignore[arg-type]
            question="问题",
            user=USER,
            request_control=control,
        )
    assert llm2.calls == 0


def test_verifier_control_error_is_not_converted_to_verification_error() -> None:
    llm = RaisingRouterLLM(RequestCancelledError("cancelled"))
    verifier = EvidenceVerifier(llm)  # type: ignore[arg-type]
    result = make_result("测试答案 [C1]")
    with pytest.raises(RequestCancelledError):
        verifier.verify("问题", USER, result)
    assert llm.calls == 1


class CancelAfterToolCallLLM:
    def __init__(self, control: RequestControl) -> None:
        self.control = control
        self.calls = 0

    def chat_with_tools(
        self,
        messages: Any,
        tools: Any,
        **kwargs: Any,
    ) -> ToolCallResponse:
        _ = messages, tools, kwargs
        self.calls += 1
        self.control.cancel()
        return ToolCallResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="search_knowledge",
                    arguments={"query": "制度"},
                )
            ],
            model="fake",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
            finish_reason="tool_calls",
        )


class RecordingRAG:
    def __init__(self) -> None:
        self.settings = make_settings()
        self.calls = 0

    def answer(self, question: str, role: Any, **kwargs: Any) -> Any:
        _ = question, role, kwargs
        self.calls += 1
        raise AssertionError("取消后不应继续检索")

    def retrieve(self, query: str, role: Any, **kwargs: Any) -> Any:
        _ = query, role, kwargs
        self.calls += 1
        raise AssertionError("取消后不应继续检索")


class RecordingDB:
    def __init__(self) -> None:
        self.calls = 0

    def fetch_one(self, query: str, params: Any = None) -> None:
        _ = query, params
        self.calls += 1


def make_agent_deps(
    llm: Any,
    *,
    control: RequestControl | None = None,
) -> AgentDependencies:
    return AgentDependencies(
        llm_client=llm,
        rag_pipeline=RecordingRAG(),  # type: ignore[arg-type]
        db_client=RecordingDB(),  # type: ignore[arg-type]
        user_context=USER,
        request_control=control,
    )


def test_single_and_agentic_agents_stop_after_cancel() -> None:
    control = RequestControl(10.0)
    llm = CancelAfterToolCallLLM(control)
    deps = make_agent_deps(llm, control=control)
    with pytest.raises(RequestCancelledError):
        run_agent("查询制度", deps)
    assert llm.calls == 1
    assert deps.rag_pipeline.calls == 0
    assert deps.db_client.calls == 0

    control2 = RequestControl(10.0)
    llm2 = CancelAfterToolCallLLM(control2)
    deps2 = make_agent_deps(llm2, control=control2)
    with pytest.raises(RequestCancelledError):
        run_agentic("查询制度", deps2)
    assert llm2.calls == 1
    assert deps2.rag_pipeline.calls == 0
    assert deps2.db_client.calls == 0


def test_run_adaptive_propagates_control_error() -> None:
    control = RequestControl(10.0)
    control.cancel()
    router = SimpleNamespace(
        classify=lambda **kwargs: (_ for _ in ()).throw(AssertionError("不应调用路由"))
    )
    with pytest.raises(RequestCancelledError):
        run_adaptive(
            "制度问题",
            make_agent_deps(object(), control=control),
            router=router,  # type: ignore[arg-type]
            request_control=control,
        )


class TrackingDB:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0

    def __enter__(self) -> Self:
        self.entered += 1
        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> bool:
        self.exited += 1
        return False


class SessionFake:
    def __init__(self, deps: AgentDependencies) -> None:
        self.deps = deps
        self.calls: list[RequestControl | None] = []
        self.cancel_on_ask = True

    def ask(self, question: str) -> AgentResult:
        _ = question
        self.calls.append(self.deps.request_control)
        if self.cancel_on_ask and self.deps.request_control is not None:
            self.deps.request_control.cancel()
            raise RequestCancelledError("cancelled")
        return make_result()


def make_api_service(
    *,
    db: TrackingDB,
    session_factory: Any,
    run_adaptive_fn: Any = None,
) -> ApiService:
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
        db_factory=lambda: db,
        identity_loader=lambda _db, employee_id: UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        session_factory=session_factory,
        run_adaptive_fn=run_adaptive_fn
        or (lambda question, deps, **kwargs: make_result()),
        run_agentic_fn=lambda question, deps, **kwargs: make_result(),
    )


def test_session_control_abort_releases_db_and_lock_and_isolates_requests() -> None:
    db = TrackingDB()
    sessions: list[SessionFake] = []

    def factory(deps: AgentDependencies, config: Any) -> SessionFake:
        _ = config
        session = SessionFake(deps)
        sessions.append(session)
        return session

    service = make_api_service(db=db, session_factory=factory)
    record = service.create_session("efficient", "E0002", "req-create")
    session = sessions[0]
    control = RequestControl(10.0)

    result, returned = service.ask_session(
        record.session_id,
        "问题",
        "E0002",
        "req-1",
        request_control=control,
    )

    assert result.status == AgentStatus.CANCELLED
    assert result.error == "request_cancelled"
    assert returned.busy is False
    assert db.entered == 2  # create_session + ask_session
    assert db.exited == 2
    assert session.calls == [control]
    assert session.deps.request_control is None

    session.cancel_on_ask = False
    second_control = RequestControl(10.0)
    second, _ = service.ask_session(
        record.session_id,
        "问题2",
        "E0002",
        "req-2",
        request_control=second_control,
    )
    assert second.status == AgentStatus.SUCCESS
    assert session.calls[-1] is second_control
    assert session.calls[-1] is not control
    assert session.deps.request_control is None


def test_chat_deadline_returns_distinct_status_and_closes_db() -> None:
    db = TrackingDB()
    captured: dict[str, Any] = {}

    def failing_adaptive(question: str, deps: AgentDependencies, **kwargs: Any) -> Any:
        _ = question, kwargs
        captured["control"] = deps.request_control
        raise RequestDeadlineExceededError("deadline")

    service = make_api_service(
        db=db,
        session_factory=lambda deps, config: SessionFake(deps),
        run_adaptive_fn=failing_adaptive,
    )
    control = RequestControl(10.0)
    result = service.chat("问题", "efficient", "E0002", "req", request_control=control)

    assert result.status == AgentStatus.DEADLINE_EXCEEDED
    assert result.error == "request_deadline_exceeded"
    assert result.termination_reason == "deadline_exceeded"
    assert captured["control"] is control
    assert db.entered == 1
    assert db.exited == 1


def test_execution_start_precheck_returns_control_abort_outcome() -> None:
    settings = make_settings()
    repository = InMemoryExecutionRepository()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
        session_repository=None,
        execution_repository=repository,
        checkpointer=SimpleNamespace(saver=object()),
        execution_node_hook=None,
    )
    service = ApiService(resources)  # type: ignore[arg-type]
    cancelled = RequestControl(10.0)
    cancelled.cancel()
    outcome = service.start_execution(
        "问题",
        "E0002",
        "req",
        request_control=cancelled,
    )
    assert outcome.result is not None
    assert outcome.result.status == AgentStatus.CANCELLED
    assert outcome.record.execution_status.value == "cancelled"
    assert outcome.record.error_summary == "request_cancelled"
    assert repository.get(outcome.record.execution_id) is not None

    clock = FakeClock()
    expired = RequestControl(1.0, clock=clock)
    clock.now = 2.0
    deadline_outcome = service.start_execution(
        "问题2",
        "E0002",
        "req2",
        request_control=expired,
    )
    assert deadline_outcome.result is not None
    assert deadline_outcome.result.status == AgentStatus.DEADLINE_EXCEEDED
    assert deadline_outcome.record.execution_status.value == "failed"
    assert deadline_outcome.record.error_summary == "request_deadline_exceeded"


def test_execution_start_control_abort_during_graph_releases_db() -> None:
    from enterpriseagent.agent.checkpoint import create_memory_checkpointer

    settings = make_settings()
    repository = InMemoryExecutionRepository()
    db = TrackingDB()
    control = RequestControl(10.0)
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=CancelAfterToolCallLLM(control),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
        session_repository=None,
        execution_repository=repository,
        checkpointer=SimpleNamespace(saver=create_memory_checkpointer()),
        execution_node_hook=None,
    )
    service = ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=lambda: db,
        identity_loader=lambda _db, employee_id: UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
    )
    outcome = service.start_execution(
        "查询制度",
        "E0002",
        "req",
        request_control=control,
    )
    assert outcome.result is not None
    assert outcome.result.status == AgentStatus.CANCELLED
    assert outcome.record.execution_status.value == "cancelled"
    assert db.entered == 1
    assert db.exited == 1


def test_mysql_client_bounds_connect_timeout_and_checks_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeConnection:
        def close(self) -> None:
            captured["closed"] = True

    def fake_connect(**kwargs: Any) -> FakeConnection:
        captured.update(kwargs)
        return FakeConnection()

    monkeypatch.setattr("enterpriseagent.db.client.pymysql.connect", fake_connect)
    clock = FakeClock()
    control = RequestControl(3.0, clock=clock)
    settings = make_settings(
        mysql_app_password="secret",
        mysql_connect_timeout=10.0,
    )
    client = MySQLClient(settings, request_control=control)
    with client:
        pass
    assert captured["connect_timeout"] == pytest.approx(3.0)
    assert captured["closed"] is True

    clock.now = 4.0
    with pytest.raises(RequestDeadlineExceededError):
        client.fetch_all("SELECT 1")


class FakeRequest:
    def __init__(self) -> None:
        self.calls = 0

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.calls >= 2


def test_disconnect_sets_cancel_and_waits_for_worker_cleanup() -> None:
    finished = {"value": False}

    def worker(*, request_control: RequestControl) -> str:
        while not request_control.is_cancelled():
            time.sleep(0.005)
        finished["value"] = True
        return "stopped"

    async def run() -> tuple[str, RequestControl]:
        control = RequestControl(5.0)
        result = await run_in_threadpool_with_control(
            FakeRequest(),  # type: ignore[arg-type]
            control,
            worker,
        )
        return result, control

    result, control = asyncio.run(run())
    assert result == "stopped"
    assert control.cancelled is True
    assert finished["value"] is True


class ControlCaptureService:
    def __init__(self) -> None:
        self.control: RequestControl | None = None

    def chat(
        self,
        question: str,
        mode: str,
        employee_id: str,
        request_id: str,
        *,
        request_control: RequestControl | None = None,
    ) -> AgentResult:
        _ = question, mode, employee_id, request_id
        self.control = request_control
        return make_result()


def test_chat_route_creates_request_control_from_settings() -> None:
    settings = make_settings(request_timeout_seconds=1.25)
    service = ControlCaptureService()
    auth = ApiAuthConfig({"token-e0002": "E0002"})
    app = create_app(
        settings=settings,
        auth_config=auth,
        service=service,  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert service.control is not None
    assert service.control.timeout_seconds == pytest.approx(1.25)


def test_build_request_control_falls_back_for_invalid_setting() -> None:
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                settings=SimpleNamespace(request_timeout_seconds=-1)
            )
        )
    )
    control = build_request_control(request)  # type: ignore[arg-type]
    assert control.timeout_seconds == pytest.approx(90.0)
