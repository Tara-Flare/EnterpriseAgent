"""API 进程内会话：所有者隔离、固定模式、TTL/容量、串行与清理测试。"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from enterpriseagent.agent import AgentDependencies
from enterpriseagent.api.app import create_app
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.schemas import ModeName
from enterpriseagent.api.service import ApiService, ModeConfig
from enterpriseagent.api.sessions import (
    SessionAccessDeniedError,
    SessionBusyError,
    SessionLimitError,
    SessionManager,
    SessionNotFoundError,
)
from enterpriseagent.config import Settings
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.tools.business import UserContext

AUTH = ApiAuthConfig({"token-e0002": "E0002", "token-e0018": "E0018"})


def make_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        final_top_k=5,
    )


def make_result(answer: str = "会话答案") -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question="会话问题",
        intent=AgentIntent.AGENTIC,
        answer=answer,
        initial_route="agentic",
        final_path="agentic",
        token_usage={"agent_answer_total": 3},
        token_usage_available={"agent_answer_total": True},
        latencies_ms={"total_ms": 2.0},
        tool_call_count=1,
        retrieval_count=0,
    )


class FakeDB:
    def __enter__(self):
        return object()

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeChatSession:
    def __init__(self, deps: AgentDependencies, config: ModeConfig | None = None) -> None:
        self.deps = deps
        self.config = config
        self.questions: list[str] = []
        self.active = 0
        self.max_active = 0
        self._state_lock = threading.Lock()

    def ask(self, question: str) -> AgentResult:
        with self._state_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self._state_lock:
            self.questions.append(question)
            self.active -= 1
        return make_result(f"回答:{question}")


def make_service(
    *,
    session_manager: SessionManager | None = None,
    identity_failure: Exception | None = None,
    session_factory_override=None,
) -> tuple[ApiService, list[FakeChatSession], list[ModeConfig]]:
    settings = make_settings()
    sessions: list[FakeChatSession] = []
    configs: list[ModeConfig] = []

    def identity_loader(db, employee_id):
        if identity_failure is not None:
            raise identity_failure
        return UserContext(
            employee_id=employee_id,
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        )

    def session_factory(deps: AgentDependencies, config: ModeConfig):
        if session_factory_override is not None:
            session = session_factory_override(deps, config)
        else:
            session = FakeChatSession(deps, config)
        sessions.append(session)
        configs.append(config)
        return session

    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
    )
    service = ApiService(
        resources,  # type: ignore[arg-type]
        session_manager=session_manager,
        db_factory=FakeDB,
        identity_loader=identity_loader,
        session_factory=session_factory,
        run_adaptive_fn=lambda *a, **k: make_result(),
        run_agentic_fn=lambda *a, **k: make_result(),
    )
    return service, sessions, configs


def test_manager_random_ids_owner_checks_ttl_and_capacity() -> None:
    now = [0.0]
    manager = SessionManager(
        max_sessions=2,
        idle_ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    first = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.EFFICIENT,
        chat_session=object(),
    )
    second = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.VERIFIED,
        chat_session=object(),
    )
    assert first.session_id != second.session_id
    assert len(first.session_id) >= 32
    assert manager.size() == 2
    assert manager.get_owned(first.session_id, "E0002") is first
    with pytest.raises(SessionAccessDeniedError):
        manager.get_owned(first.session_id, "E0018")
    with pytest.raises(SessionAccessDeniedError):
        manager.delete_owned(first.session_id, "E0018")

    third = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.AGENTIC,
        chat_session=object(),
    )
    assert manager.size() == 2
    with pytest.raises(SessionNotFoundError):
        manager.get_owned(first.session_id, "E0002")
    assert manager.get_owned(third.session_id, "E0002") is third

    now[0] = 11.0
    with pytest.raises(SessionNotFoundError):
        manager.get_owned(third.session_id, "E0002")
    assert manager.size() == 0

    fourth = manager.create(
        owner_employee_id="E0018",
        mode=ModeName.EFFICIENT,
        chat_session=object(),
    )
    now[0] = 22.0
    assert manager.purge_expired() == 1
    assert manager.size() == 0
    with pytest.raises(SessionNotFoundError):
        manager.delete_owned(fourth.session_id, "E0018")


def test_session_modes_are_fixed_and_owner_isolated_via_http() -> None:
    service, sessions, configs = make_service()
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers_a = {"Authorization": "Bearer token-e0002"}
        headers_b = {"Authorization": "Bearer token-e0018"}
        assert client.post("/api/v1/sessions").status_code == 401
        created = client.post(
            "/api/v1/sessions",
            json={"mode": "verified"},
            headers=headers_a,
        )
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        assert created.json()["mode"] == "verified"
        assert configs[-1].enable_evidence_verifier is True
        assert configs[-1].enable_planning_optimization is True
        assert configs[-1].enable_context_resolution is True

        # 消息体不允许携带 mode/身份字段修改会话配置
        invalid = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "那2025年呢？", "mode": "agentic"},
            headers=headers_a,
        )
        assert invalid.status_code == 422

        first = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "查询2026年年假余额"},
            headers=headers_a,
        )
        assert first.status_code == 200
        assert first.json()["session_id"] == session_id
        assert first.json()["answer"] == "回答:查询2026年年假余额"
        assert sessions[-1].questions == ["查询2026年年假余额"]

        second = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "那2025年呢？"},
            headers=headers_a,
        )
        assert second.status_code == 200
        assert sessions[-1].questions[-1] == "那2025年呢？"

        forbidden = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "越权读取"},
            headers=headers_b,
        )
        assert forbidden.status_code == 403
        forbidden_delete = client.delete(
            f"/api/v1/sessions/{session_id}",
            headers=headers_b,
        )
        assert forbidden_delete.status_code == 403

        deleted = client.delete(f"/api/v1/sessions/{session_id}", headers=headers_a)
        assert deleted.status_code == 204
        missing = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "已删除"},
            headers=headers_a,
        )
        assert missing.status_code == 404


def test_session_create_maps_agentic_and_efficient_modes() -> None:
    service, sessions, configs = make_service()
    efficient = service.create_session("efficient", "E0002", "req-eff")
    assert efficient.mode == ModeName.EFFICIENT
    assert configs[-1].execution == "adaptive"
    assert configs[-1].enable_evidence_termination is False
    assert configs[-1].enable_evidence_verifier is False
    assert configs[-1].enable_planning_optimization is False
    assert configs[-1].enable_context_resolution is True
    assert sessions[-1].config is configs[-1]

    agentic = service.create_session("agentic", "E0002", "req-ag")
    assert agentic.mode == ModeName.AGENTIC
    assert configs[-1].execution == "agentic"
    assert configs[-1].enable_evidence_verifier is False
    assert configs[-1].enable_context_resolution is False


def test_same_session_messages_are_serialized() -> None:
    service, sessions, _ = make_service(
        session_manager=SessionManager(max_sessions=4, idle_ttl_seconds=60.0)
    )
    record = service.create_session("efficient", "E0002", "req-create")
    errors: list[Exception] = []
    results: list[AgentResult] = []

    def worker(question: str) -> None:
        try:
            result, _ = service.ask_session(
                record.session_id,
                question,
                "E0002",
                "req-" + question,
            )
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - 测试收集线程异常
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=("并发问题一",)),
        threading.Thread(target=worker, args=("并发问题二",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert errors == []
    assert len(results) == 2
    assert sessions[-1].max_active == 1
    assert sorted(sessions[-1].questions) == ["并发问题一", "并发问题二"]


def test_session_identity_failure_returns_safe_authentication_error() -> None:
    service, _, _ = make_service(identity_failure=RuntimeError("TOTP_SECRET"))
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        response = client.post(
            "/api/v1/sessions",
            json={"mode": "efficient"},
            headers={"Authorization": "Bearer token-e0002"},
        )
    assert response.status_code == 503
    assert "TOTP_SECRET" not in response.text


def test_session_ttl_expiry_via_api_returns_404() -> None:
    now = [0.0]
    manager = SessionManager(max_sessions=4, idle_ttl_seconds=5.0, clock=lambda: now[0])
    service, _, _ = make_service(session_manager=manager)
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        created = client.post("/api/v1/sessions", headers=headers)
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        now[0] = 6.0
        expired = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "过期了吗？"},
            headers=headers,
        )
        assert expired.status_code == 404



def test_busy_session_blocks_eviction_expiry_and_delete() -> None:
    now = [0.0]
    manager = SessionManager(
        max_sessions=1,
        idle_ttl_seconds=5.0,
        clock=lambda: now[0],
    )
    created = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.EFFICIENT,
        chat_session=object(),
    )
    acquired = manager.acquire_owned(created.session_id, "E0002")
    assert acquired.busy is True
    now[0] = 10.0
    assert manager.purge_expired() == 0
    assert manager.size() == 1
    with pytest.raises(SessionLimitError):
        manager.create(
            owner_employee_id="E0002",
            mode=ModeName.VERIFIED,
            chat_session=object(),
        )
    with pytest.raises(SessionBusyError):
        manager.delete_owned(created.session_id, "E0002")
    manager.release_owned(created.session_id, "E0002")
    assert manager.get_owned(created.session_id, "E0002").busy is False
    manager.delete_owned(created.session_id, "E0002")
    with pytest.raises(SessionNotFoundError):
        manager.get_owned(created.session_id, "E0002")


def test_delete_waits_for_inflight_message_before_removing_session() -> None:
    class BlockingSession(FakeChatSession):
        def __init__(self, deps, config=None) -> None:
            super().__init__(deps, config)
            self.started = threading.Event()
            self.release = threading.Event()

        def ask(self, question: str) -> AgentResult:
            self.started.set()
            assert self.release.wait(timeout=3.0)
            return make_result(f"完成:{question}")

    service, sessions, _ = make_service(
        session_factory_override=lambda deps, config: BlockingSession(deps, config)
    )
    record = service.create_session("efficient", "E0002", "req-create")
    session = sessions[-1]
    message_result: list[AgentResult] = []
    errors: list[Exception] = []
    delete_done = threading.Event()

    def ask_worker() -> None:
        try:
            result, _ = service.ask_session(
                record.session_id, "执行中消息", "E0002", "req-msg"
            )
            message_result.append(result)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def delete_worker() -> None:
        try:
            service.delete_session(record.session_id, "E0002", "req-del")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            delete_done.set()

    ask_thread = threading.Thread(target=ask_worker)
    ask_thread.start()
    assert session.started.wait(timeout=2.0)
    delete_thread = threading.Thread(target=delete_worker)
    delete_thread.start()
    time.sleep(0.05)
    assert not delete_done.is_set()
    session.release.set()
    ask_thread.join(timeout=3.0)
    delete_thread.join(timeout=3.0)
    assert errors == []
    assert message_result[0].answer == "完成:执行中消息"
    assert delete_done.is_set()
    with pytest.raises(SessionNotFoundError):
        service.ask_session(record.session_id, "删除后消息", "E0002", "req-after")


def test_session_messages_use_fresh_db_client_per_request() -> None:
    db_objects: list[object] = []

    class TrackingDB:
        def __enter__(self):
            value = object()
            db_objects.append(value)
            return value

        def __exit__(self, exc_type, exc, tb):
            return False

    service, sessions, _ = make_service()
    service._db_factory = TrackingDB  # type: ignore[attr-defined]
    record = service.create_session("efficient", "E0002", "req-create")
    session = sessions[-1]
    seen: list[int] = []
    original_ask = session.ask

    def tracking_ask(question: str) -> AgentResult:
        seen.append(id(session.deps.db_client))
        return original_ask(question)

    session.ask = tracking_ask  # type: ignore[method-assign]
    service.ask_session(record.session_id, "第一轮", "E0002", "req-1")
    service.ask_session(record.session_id, "第二轮", "E0002", "req-2")
    assert len(seen) == 2
    assert seen[0] != seen[1]
    assert len({id(item) for item in db_objects}) >= 3


def test_session_message_includes_agent_diagnostics() -> None:
    service, _, _ = make_service()
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        created = client.post(
            "/api/v1/sessions",
            json={"mode": "efficient"},
            headers=headers,
        )
        session_id = created.json()["session_id"]
        response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "诊断测试"},
            headers=headers,
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["agent_diagnostics"]["iterations"] == 0
    assert payload["agent_diagnostics"]["requested_tool_call_count"] == 0
    assert payload["agent_diagnostics"]["verifier_calls"] is None
    assert "route_reason" not in payload
