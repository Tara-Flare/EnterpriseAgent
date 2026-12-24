"""P6.3 FastAPI SSE 流式响应测试（全部使用 Fake，不调用真实外部服务）。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from enterpriseagent.agent import AgentDependencies
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.service import (
    ApiAuthenticationError,
    ApiService,
    InfrastructureError,
)
from enterpriseagent.api.sessions import SessionAccessDeniedError
from enterpriseagent.api.sse import (
    SSE_HEARTBEAT_FRAME,
    EventStreamBridge,
    format_sse_event,
    start_sse_stream,
)
from enterpriseagent.config import Settings
from enterpriseagent.events import (
    TERMINAL_EVENT_TYPES,
    EventSink,
    EventType,
    ExecutionEvent,
    emit_event,
)
from enterpriseagent.request_control import (
    RequestCancelledError,
    RequestControl,
    RequestDeadlineExceededError,
)
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.tools.business import UserContext

AUTH = ApiAuthConfig({"token-e0002": "E0002"})


def make_settings(**updates: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com/v1",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "final_top_k": 5,
    }
    data.update(updates)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


def make_result(answer: str = "SSE 答案") -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question="问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        initial_route="knowledge",
        final_path="knowledge",
        token_usage={"llm_total": 3},
        token_usage_available={"llm_total": True},
        latencies_ms={"total_ms": 2.0},
    )


def parse_sse(body: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for raw in body.split("\n\n"):
        block = raw.strip()
        if not block or block.startswith(":"):
            continue
        frame: dict[str, Any] = {}
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                frame["id"] = line[3:].strip()
            elif line.startswith("event:"):
                frame["event"] = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frame["data"] = json.loads("\n".join(data_lines))
        frames.append(frame)
    return frames


def heartbeat_count(body: str) -> int:
    return body.count(SSE_HEARTBEAT_FRAME.strip())


class FakeSSEService:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.fail: Exception | None = None
        self.sleep_seconds = 0.0
        self.session_denied = False
        self.session_result: AgentResult | None = None

    def get_identity(self, employee_id: str) -> UserContext:
        return UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        )

    def validate_session_access(self, session_id: str, employee_id: str) -> Any:
        _ = session_id, employee_id
        if self.session_denied:
            raise SessionAccessDeniedError("无权访问该会话")
        return SimpleNamespace(session_id=session_id)

    def _emit_progress(self, event_sink: EventSink | None) -> None:
        if event_sink is None:
            return
        emit_event(event_sink, EventType.ROUTE_STARTED, {"mode": "efficient"})
        emit_event(
            event_sink,
            EventType.ROUTE_FINISHED,
            {"route": "knowledge", "status": "selected"},
        )
        emit_event(event_sink, EventType.NODE_STARTED, {"node": "knowledge"})
        emit_event(event_sink, EventType.NODE_FINISHED, {"node": "knowledge"})

    def chat(
        self,
        question: str,
        mode: str,
        employee_id: str,
        request_id: str,
        *,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> AgentResult:
        _ = question, mode, employee_id, request_id
        self.events.append("chat")
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        if request_control is not None:
            request_control.check()
        if self.fail is not None:
            raise self.fail
        self._emit_progress(event_sink)
        return make_result()

    def ask_session(
        self,
        session_id: str,
        question: str,
        employee_id: str,
        request_id: str,
        *,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> tuple[AgentResult, Any]:
        _ = session_id, question, employee_id, request_id
        self.events.append("session")
        if self.fail is not None:
            raise self.fail
        self._emit_progress(event_sink)
        return self.session_result or make_result(), SimpleNamespace(
            session_id=session_id
        )


def make_client(service: Any, *, settings: Settings | None = None) -> TestClient:
    return TestClient(
        create_app(
            settings=settings or make_settings(),
            auth_config=AUTH,
            service=service,
        )
    )


def test_chat_stream_event_order_final_matches_json_and_headers() -> None:
    service = FakeSSEService()
    with make_client(service) as client:
        headers = {
            "Authorization": "Bearer token-e0002",
            "X-Request-ID": "req-same",
        }
        json_response = client.post(
            "/api/v1/chat",
            json={"question": "问题", "mode": "efficient"},
            headers=headers,
        )
        assert json_response.status_code == 200

        response = client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
            headers=headers,
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    frames = parse_sse(response.text)
    assert [frame["event"] for frame in frames] == [
        "started",
        "route_started",
        "route_finished",
        "node_started",
        "node_finished",
        "final",
    ]
    assert [frame["id"] for frame in frames] == ["1", "2", "3", "4", "5", "6"]
    final_data = frames[-1]["data"]
    assert final_data["event_type"] == "final"
    assert final_data["sequence"] == 6
    assert final_data["payload"]["status"] == "success"
    assert final_data["payload"]["answer"] == "SSE 答案"
    assert final_data["payload"] == json_response.json()
    terminal = [
        frame
        for frame in frames
        if frame["event"]
        in {"final", "error", "cancelled", "deadline_exceeded"}
    ]
    assert len(terminal) == 1


def test_session_stream_order_and_final() -> None:
    service = FakeSSEService()
    with make_client(service) as client:
        response = client.post(
            "/api/v1/sessions/session-1/messages/stream",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    frames = parse_sse(response.text)
    assert [frame["event"] for frame in frames] == [
        "started",
        "route_started",
        "route_finished",
        "node_started",
        "node_finished",
        "final",
    ]
    assert frames[-1]["data"]["payload"]["session_id"] == "session-1"
    assert frames[-1]["data"]["payload"]["answer"] == "SSE 答案"


def test_stream_preflight_errors_keep_http_semantics() -> None:
    service = FakeSSEService()

    class AuthFailService(FakeSSEService):
        def get_identity(self, employee_id: str) -> UserContext:
            _ = employee_id
            raise ApiAuthenticationError("invalid identity")

    with make_client(AuthFailService()) as auth_client:
        auth_failure = auth_client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert auth_failure.status_code == 401
    assert not auth_failure.headers["content-type"].startswith("text/event-stream")

    with make_client(service) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        invalid = client.post(
            "/api/v1/chat/stream",
            json={"question": "   ", "mode": "efficient"},
            headers=headers,
        )
        assert invalid.status_code == 422
        assert not invalid.headers["content-type"].startswith("text/event-stream")

        unauthorized = client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
        )
        assert unauthorized.status_code == 401
        assert not unauthorized.headers["content-type"].startswith("text/event-stream")

        service.session_denied = True
        denied = client.post(
            "/api/v1/sessions/session-1/messages/stream",
            json={"question": "问题"},
            headers=headers,
        )
        assert denied.status_code == 403
        assert not denied.headers["content-type"].startswith("text/event-stream")


@pytest.mark.parametrize(
    ("error", "expected_event", "expected_category"),
    [
        (RequestCancelledError("cancelled"), "cancelled", None),
        (RequestDeadlineExceededError("deadline"), "deadline_exceeded", None),
        (RuntimeError("SECRET_INTERNAL"), "error", "route_error"),
        (ApiAuthenticationError("SECRET_AUTH"), "error", "authentication_error"),
        (
            InfrastructureError("database_unavailable"),
            "error",
            "infrastructure_error",
        ),
    ],
)
def test_stream_terminal_errors_are_single_and_sanitized(
    error: Exception,
    expected_event: str,
    expected_category: str | None,
) -> None:
    service = FakeSSEService()
    service.fail = error
    with make_client(service) as client:
        response = client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = parse_sse(response.text)
    assert frames[-1]["event"] == expected_event
    if expected_category is not None:
        assert frames[-1]["data"]["payload"]["category"] == expected_category
    assert len(
        [
            frame
            for frame in frames
            if frame["event"]
            in {"final", "error", "cancelled", "deadline_exceeded"}
        ]
    ) == 1
    assert "final" not in [frame["event"] for frame in frames]
    assert "SECRET_INTERNAL" not in response.text
    assert "SECRET_AUTH" not in response.text


def test_stream_heartbeat_for_slow_worker() -> None:
    service = FakeSSEService()
    service.sleep_seconds = 0.12
    settings = make_settings(sse_heartbeat_seconds=0.02)
    with make_client(service, settings=settings) as client:
        response = client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    assert heartbeat_count(response.text) >= 1
    frames = parse_sse(response.text)
    assert frames[-1]["event"] == "final"


def test_stream_slow_client_and_full_queue_keep_terminal() -> None:
    class BurstService(FakeSSEService):
        def chat(self, *args: Any, **kwargs: Any) -> AgentResult:
            sink = kwargs["event_sink"]
            for index in range(10):
                emit_event(
                    sink,
                    EventType.TOOL_STARTED,
                    {"tool_name": f"tool-{index}"},
                )
            return make_result()

    service = BurstService()
    settings = make_settings(sse_queue_max_size=2)
    with make_client(service, settings=settings) as client:
        response = client.post(
            "/api/v1/chat/stream",
            json={"question": "问题", "mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    frames = parse_sse(response.text)
    assert frames[-1]["event"] == "final"
    assert len(
        [
            frame
            for frame in frames
            if frame["event"]
            in {"final", "error", "cancelled", "deadline_exceeded"}
        ]
    ) == 1


def test_event_bridge_drops_progress_but_never_terminal() -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        sink = EventSink("req-bridge")
        bridge = EventStreamBridge(loop, max_queue_size=2)
        unsubscribe = sink.subscribe(bridge.publish)
        try:
            for index in range(10):
                sink.emit(EventType.TOOL_STARTED, {"tool_name": f"tool-{index}"})
            sink.emit(EventType.FINAL, {"status": "success", "answer": "ok"})
            await asyncio.sleep(0.01)
            events: list[ExecutionEvent] = []
            while not bridge.empty():
                event = await bridge.get(timeout=0.1)
                assert event is not None
                events.append(event)
            assert events[-1].event_type is EventType.FINAL
            assert len(events) <= 2
            assert bridge.dropped_progress_count > 0
        finally:
            unsubscribe()
            bridge.close()

    asyncio.run(run())


def test_stream_disconnect_cancels_control_and_waits_worker_cleanup() -> None:
    finished = threading.Event()
    control = RequestControl(10.0)
    sink = EventSink("req-disconnect")

    def slow_func(*, request_control: RequestControl, event_sink: EventSink) -> AgentResult:
        emit_event(event_sink, EventType.STARTED, {"mode": "efficient"})
        while not request_control.is_cancelled():
            time.sleep(0.005)
        finished.set()
        return make_result()

    async def run() -> None:
        response = start_sse_stream(
            request_control=control,
            event_sink=sink,
            func=slow_func,
            heartbeat_seconds=0.05,
            max_queue_size=4,
        )
        iterator = response.body_iterator
        first = await anext(iterator)
        assert "event: started" in first
        assert finished.is_set() is False
        await iterator.aclose()
        assert control.cancelled is True
        assert finished.is_set() is True

    asyncio.run(run())


class TrackingDB:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0

    def __enter__(self) -> Self:
        self.entered += 1
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.exited += 1
        return False


class SessionFake:
    def __init__(self, deps: AgentDependencies) -> None:
        self.deps = deps
        self.calls = 0

    def ask(self, question: str) -> AgentResult:
        _ = question
        self.calls += 1
        sink = self.deps.event_sink
        emit_event(sink, EventType.NODE_STARTED, {"node": "session"})
        emit_event(sink, EventType.NODE_FINISHED, {"node": "session"})
        return make_result()


def make_session_service() -> tuple[ApiService, TrackingDB, list[SessionFake]]:
    settings = make_settings()
    db = TrackingDB()
    sessions: list[SessionFake] = []

    def factory(deps: AgentDependencies, config: Any) -> SessionFake:
        _ = config
        session = SessionFake(deps)
        sessions.append(session)
        return session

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
    service = ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=lambda: db,
        identity_loader=lambda _db, employee_id: UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        session_factory=factory,
        run_adaptive_fn=lambda question, deps, **kwargs: make_result(),
    )
    return service, db, sessions


def test_session_stream_releases_lock_and_db_and_isolates_events() -> None:
    service, db, sessions = make_session_service()
    record = service.create_session("efficient", "E0002", "req-create")
    app = create_app(
        settings=make_settings(),
        auth_config=AUTH,
        service=service,
    )
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/sessions/{record.session_id}/messages/stream",
            json={"question": "问题"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 200
    frames = parse_sse(response.text)
    assert frames[-1]["event"] == "final"
    assert frames[-1]["data"]["request_id"] == response.headers["X-Request-ID"]
    assert sessions[0].calls == 1
    assert record.busy is False
    assert record.lock.acquire(blocking=False) is True
    record.lock.release()
    assert db.entered == 3  # create_session + preflight identity + stream message
    assert db.exited == 3
    assert record.chat_session.deps.event_sink is None
    assert record.chat_session.deps.request_control is None


def test_event_sink_subscribe_is_live_only_and_isolated() -> None:
    sink = EventSink("req-subscribe")
    sink.emit(EventType.STARTED, {"mode": "efficient"})
    received: list[ExecutionEvent] = []
    unsubscribe = sink.subscribe(received.append)
    event = sink.emit(EventType.NODE_STARTED, {"node": "knowledge"})
    assert event is not None
    assert received == [event]
    unsubscribe()
    sink.emit(EventType.NODE_FINISHED, {"node": "knowledge"})
    assert len(received) == 1

    failing_received: list[ExecutionEvent] = []

    def failing_callback(item: ExecutionEvent) -> None:
        _ = item
        raise RuntimeError("SECRET_CALLBACK_FAILURE")

    sink.subscribe(failing_callback)
    sink.subscribe(failing_received.append)
    assert sink.emit(EventType.TOOL_STARTED, {"tool_name": "x"}) is not None
    assert len(failing_received) == 1


def test_concurrent_sse_streams_are_request_isolated() -> None:
    async def run_stream(tag: str) -> tuple[str, list[str]]:
        control = RequestControl(5.0)
        sink = EventSink(tag)

        def worker(*, request_control: RequestControl, event_sink: EventSink) -> AgentResult:
            _ = request_control
            emit_event(event_sink, EventType.NODE_STARTED, {"node": tag})
            return make_result(tag)

        def finalize(result: AgentResult) -> None:
            emit_event(
                sink,
                EventType.FINAL,
                {"status": "success", "answer": result.answer},
            )

        response = start_sse_stream(
            request_control=control,
            event_sink=sink,
            func=worker,
            finalize=finalize,
            started_payload={"path": tag},
            heartbeat_seconds=0.05,
            max_queue_size=4,
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return tag, chunks

    async def run() -> list[tuple[str, list[str]]]:
        return await asyncio.gather(run_stream("req-a"), run_stream("req-b"))

    results = asyncio.run(run())
    for tag, chunks in results:
        frames = parse_sse("".join(chunks))
        assert frames[0]["event"] == "started"
        assert frames[-1]["event"] == "final"
        assert frames[-1]["data"]["request_id"] == tag
        assert frames[-1]["data"]["payload"]["answer"] == tag
        assert all(frame["data"]["request_id"] == tag for frame in frames)
        assert len(
            [
                frame
                for frame in frames
                if frame["event"]
                in {"final", "error", "cancelled", "deadline_exceeded"}
            ]
        ) == 1


def test_sse_frame_contains_id_event_data() -> None:
    sink = EventSink("req-frame")
    event = sink.emit(EventType.STARTED, {"mode": "efficient"})
    assert event is not None
    frame = format_sse_event(event)
    assert "id: 1\n" in frame
    assert "event: started\n" in frame
    data_line = next(line for line in frame.splitlines() if line.startswith("data:"))
    payload = json.loads(data_line[5:].strip())
    assert payload["request_id"] == "req-frame"
    assert payload["event_type"] == "started"
    assert payload["payload"] == {"mode": "efficient"}


def test_terminal_types_constant_matches_contract() -> None:
    assert {item.value for item in TERMINAL_EVENT_TYPES} == {
        "final",
        "error",
        "cancelled",
        "deadline_exceeded",
    }
