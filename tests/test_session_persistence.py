"""P4.2 SessionSnapshot、SessionRepository 与 SessionManager 恢复测试。"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from enterpriseagent.agent import AgentDependencies, ChatSession
from enterpriseagent.agent.session import SessionSnapshot
from enterpriseagent.agent.session_repository import (
    InMemorySessionRepository,
    SessionRepositoryConfigurationError,
    SessionRepositoryError,
    SessionRepositoryResource,
    initialize_session_repository,
    open_session_repository,
)
from enterpriseagent.api.schemas import ModeName
from enterpriseagent.api.service import ApiService
from enterpriseagent.api.sessions import (
    SessionAccessDeniedError,
    SessionManager,
    SessionNotFoundError,
)
from enterpriseagent.config import Settings
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.llm import ChatMessage, ChatRole
from enterpriseagent.tools.business import UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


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


class FakeIdentityDB:
    def __init__(self, rows: dict[str, dict[str, Any]] | None = None) -> None:
        self.rows = rows or {
            "E0002": {
                "employee_id": "E0002",
                "role": "employee",
                "department": "hr",
            },
            "E0018": {
                "employee_id": "E0018",
                "role": "employee",
                "department": "finance",
            },
        }

    def fetch_one(self, query: str, params: tuple[Any, ...]):
        _ = query
        employee_id = str(params[0]) if params else ""
        row = self.rows.get(employee_id)
        if row is None:
            return None
        return {"status": "active", **row}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def make_deps(
    *,
    user: UserContext = USER,
    db: FakeIdentityDB | None = None,
) -> AgentDependencies:
    settings = make_settings()
    return AgentDependencies(
        llm_client=object(),  # type: ignore[arg-type]
        rag_pipeline=SimpleNamespace(settings=settings),  # type: ignore[arg-type]
        db_client=db or FakeIdentityDB(),  # type: ignore[arg-type]
        user_context=user,
        top_k=5,
    )


def fake_runner(question: str, deps: AgentDependencies, **kwargs) -> AgentResult:
    _ = deps, kwargs
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question=question,
        intent=AgentIntent.AGENTIC,
        answer=f"回答:{question}",
        business_evidence=[
            {
                "tool_name": "get_leave_balance",
                "arguments": {"year": 2026},
                "status": "success",
                "result": {
                    "employee_id": "E0002",
                    "year": 2026,
                    "remaining_days": 8,
                },
                "computed": None,
            }
        ],
        token_usage={"agent_answer_total": 7},
        token_usage_available={"agent_answer_total": True},
        latencies_ms={"total_ms": 2.0},
    )


def make_chat_session(
    *,
    user: UserContext = USER,
    db: FakeIdentityDB | None = None,
) -> ChatSession:
    return ChatSession(
        make_deps(user=user, db=db),
        runner=fake_runner,
    )


def snapshot_restorer(snapshot: SessionSnapshot) -> ChatSession:
    session = make_chat_session()
    session.restore_snapshot(snapshot)
    session.validate_restored_state()
    return session


def test_session_snapshot_roundtrip_excludes_runtime_dependencies() -> None:
    session = make_chat_session()
    result = session.ask("查询我的2026年年假余额")
    assert result.status == AgentStatus.SUCCESS
    session.structured_context = {
        "target_employee_id": "self",
        "year": 2026,
        "intent": "leave_balance",
    }
    snapshot = session.to_snapshot(
        session_id="session-1",
        owner_employee_id="E0002",
        mode="efficient",
        created_at=1000.0,
        last_accessed_at=1010.0,
    )
    dumped = snapshot.model_dump(mode="json")
    for runtime_key in ("deps", "llm_client", "db_client", "rag_pipeline", "lock"):
        assert runtime_key not in dumped
    assert snapshot.history[0].role == ChatRole.USER
    assert snapshot.default_year == 2026
    assert snapshot.history_targets == ["E0002"]
    assert snapshot.business_evidence[0]["captured_at"] > 0
    assert snapshot.token_usage == {"agent_answer_total": 7}
    assert snapshot.token_usage_available == {"agent_answer_total": True}

    restored_json = SessionSnapshot.model_validate_json(
        snapshot.model_dump_json()
    )
    restored = make_chat_session()
    restored.restore_snapshot(restored_json)
    restored.validate_restored_state()
    assert [message.content for message in restored.history] == [
        "查询我的2026年年假余额",
        "回答:查询我的2026年年假余额",
    ]
    assert restored.structured_context == snapshot.structured_context
    assert restored.default_year == 2026
    assert restored.history_targets == {"E0002"}
    assert len(restored.business_evidence) == 1
    assert restored.token_usage == snapshot.token_usage
    assert restored.token_usage_available == snapshot.token_usage_available
    assert restored.history_token_budget_tokens == snapshot.history_token_budget_tokens
    assert restored.fact_ttl_seconds == snapshot.fact_ttl_seconds


def test_in_memory_session_repository_crud_and_copy_isolation() -> None:
    repository = InMemorySessionRepository()
    snapshot = SessionSnapshot(
        session_id="sid-1",
        owner_employee_id="E0002",
        mode="efficient",
        history=[ChatMessage(role=ChatRole.USER, content="第一轮")],
        created_at=1000.0,
        last_accessed_at=1000.0,
    )
    repository.create(snapshot)
    loaded = repository.get("sid-1")
    assert loaded == snapshot
    loaded.structured_context["city"] = "北京"
    assert repository.get("sid-1").structured_context == {}
    repository.update(loaded)
    assert repository.get("sid-1").structured_context == {"city": "北京"}
    with pytest.raises(SessionRepositoryError):
        repository.create(snapshot)
    repository.delete("sid-1")
    assert repository.get("sid-1") is None
    repository.delete("missing")


def test_session_manager_restores_snapshot_with_new_runtime_dependencies() -> None:
    repository = InMemorySessionRepository()
    now = [1000.0]
    manager = SessionManager(
        max_sessions=4,
        idle_ttl_seconds=10.0,
        clock=lambda: now[0],
        repository=repository,
        session_restorer=snapshot_restorer,
    )
    session = make_chat_session()
    record = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.EFFICIENT,
        chat_session=session,
    )
    acquired = manager.acquire_owned(record.session_id, "E0002")
    acquired.chat_session.structured_context = {
        "target_employee_id": "self",
        "year": 2026,
    }
    acquired.chat_session.ask("查询我的2026年年假余额")
    manager.release_owned(record.session_id, "E0002")
    stored = repository.get(record.session_id)
    assert stored is not None
    assert len(stored.history) == 2
    assert stored.structured_context["year"] == 2026

    # 模拟 FastAPI 重启：新的 SessionManager + 空内存缓存，同一 Repository
    restarted = SessionManager(
        max_sessions=4,
        idle_ttl_seconds=10.0,
        clock=lambda: now[0],
        repository=repository,
        session_restorer=snapshot_restorer,
    )
    restored = restarted.get_owned(record.session_id, "E0002")
    assert restored.chat_session is not session
    assert restored.owner_employee_id == "E0002"
    assert [message.content for message in restored.chat_session.history] == [
        "查询我的2026年年假余额",
        "回答:查询我的2026年年假余额",
    ]
    assert restored.chat_session.structured_context == {
        "target_employee_id": "self",
        "year": 2026,
    }
    assert restored.chat_session.default_year == 2026
    assert len(restored.chat_session.business_evidence) == 1
    assert restored.chat_session.token_usage == {"agent_answer_total": 7}
    assert "deps" not in restored.chat_session.to_snapshot(
        session_id=record.session_id,
        owner_employee_id="E0002",
        mode="efficient",
        created_at=now[0],
        last_accessed_at=now[0],
    ).model_dump()

    # 其他用户不能读取或删除持久化会话
    with pytest.raises(SessionAccessDeniedError):
        restarted.get_owned(record.session_id, "E0018")
    with pytest.raises(SessionAccessDeniedError):
        restarted.delete_owned(record.session_id, "E0018")


def test_persisted_session_ttl_and_delete_cannot_restore() -> None:
    repository = InMemorySessionRepository()
    now = [1000.0]
    manager = SessionManager(
        max_sessions=4,
        idle_ttl_seconds=10.0,
        clock=lambda: now[0],
        repository=repository,
        session_restorer=snapshot_restorer,
    )
    record = manager.create(
        owner_employee_id="E0002",
        mode=ModeName.EFFICIENT,
        chat_session=make_chat_session(),
    )
    manager.clear()
    restarted = SessionManager(
        max_sessions=4,
        idle_ttl_seconds=10.0,
        clock=lambda: now[0],
        repository=repository,
        session_restorer=snapshot_restorer,
    )
    assert restarted.get_owned(record.session_id, "E0002").session_id == record.session_id
    restarted.delete_owned(record.session_id, "E0002")
    assert repository.get(record.session_id) is None
    with pytest.raises(SessionNotFoundError):
        restarted.get_owned(record.session_id, "E0002")

    second = restarted.create(
        owner_employee_id="E0002",
        mode=ModeName.EFFICIENT,
        chat_session=make_chat_session(),
    )
    restarted.clear()
    now[0] = 1011.0
    with pytest.raises(SessionNotFoundError):
        restarted.get_owned(second.session_id, "E0002")
    assert repository.get(second.session_id) is None


def test_restored_expired_business_evidence_is_cleared() -> None:
    session = make_chat_session()
    session.history = [
        ChatMessage(role=ChatRole.USER, content="查询年假"),
        ChatMessage(role=ChatRole.ASSISTANT, content="历史回答"),
    ]
    session.structured_context = {"year": 2026, "city": "北京"}
    session.default_year = 2026
    session.history_targets = {"E0002"}
    session.fact_ttl_seconds = 300.0
    session.business_evidence = [
        {
            "tool_name": "get_leave_balance",
            "arguments": {"year": 2026},
            "status": "success",
            "result": {"employee_id": "E0002", "remaining_days": 8},
            "computed": None,
            "captured_at": time.time() - 301.0,
        }
    ]
    snapshot = session.to_snapshot(
        session_id="sid-expired",
        owner_employee_id="E0002",
        mode="efficient",
        created_at=1000.0,
        last_accessed_at=1000.0,
    )
    restored = make_chat_session()
    restored.restore_snapshot(snapshot)
    restored.validate_restored_state()
    assert restored.history == []
    assert restored.structured_context == {}
    assert restored.business_evidence == []
    assert restored.history_targets == set()
    assert restored.default_year is None


def test_open_session_repository_memory_postgres_and_initialization() -> None:
    memory = open_session_repository(make_settings())
    assert memory.backend == "memory"
    assert isinstance(memory.repository, InMemorySessionRepository)
    memory.close()
    assert memory.closed is True

    with pytest.raises(SessionRepositoryConfigurationError):
        open_session_repository(
            make_settings(agent_session_repository_backend="postgres")
        )

    calls: list[dict[str, Any]] = []

    class FakePool:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    resource = open_session_repository(
        make_settings(
            agent_session_repository_backend="postgres",
            postgres_dsn="postgresql://user:pass@localhost:5432/db",
            postgres_pool_min_size=2,
            postgres_pool_max_size=4,
        ),
        pool_factory=lambda **kwargs: FakePool(**kwargs),
    )
    assert resource.backend == "postgres"
    assert resource.repository is not None
    assert calls == [
        {
            "conninfo": "postgresql://user:pass@localhost:5432/db",
            "min_size": 2,
            "max_size": 4,
            "open": True,
        }
    ]
    resource.close()
    assert resource.closed is True
    with pytest.raises(SessionRepositoryConfigurationError):
        initialize_session_repository(
            SessionRepositoryResource(
                backend="memory",
                repository=InMemorySessionRepository(),
            )
        )


def test_api_service_restores_persisted_session_across_service_instances() -> None:
    repository = InMemorySessionRepository()
    resource = SessionRepositoryResource(
        backend="memory",
        repository=repository,
    )
    settings = make_settings()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=object(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
        session_repository=resource,
    )
    seen: list[tuple[str, list[str]]] = []

    def runner(question: str, deps: AgentDependencies, **kwargs) -> AgentResult:
        _ = deps, kwargs
        history = list(kwargs.get("history") or [])
        seen.append((question, [message.content for message in history]))
        return AgentResult(
            status=AgentStatus.SUCCESS,
            question=question,
            intent=AgentIntent.AGENTIC,
            answer=f"回答:{question}",
            token_usage={"llm_total": 2},
            token_usage_available={"llm_total": True},
            latencies_ms={"total_ms": 1.0},
        )

    def factory(deps: AgentDependencies, config: Any) -> ChatSession:
        _ = config
        return ChatSession(deps, runner=runner)

    def make_service() -> ApiService:
        return ApiService(
            resources,  # type: ignore[arg-type]
            db_factory=FakeIdentityDB,
            identity_loader=lambda db, employee_id: USER,
            session_factory=factory,
            run_adaptive_fn=lambda *a, **k: runner("x", make_deps()),
            run_agentic_fn=lambda *a, **k: runner("x", make_deps()),
        )

    first_service = make_service()
    record = first_service.create_session("efficient", "E0002", "req-create")
    first_service.ask_session(record.session_id, "第一轮问题", "E0002", "req-1")

    second_service = make_service()
    second_service.ask_session(record.session_id, "第二轮问题", "E0002", "req-2")
    assert seen[-1] == (
        "第二轮问题",
        ["第一轮问题", "回答:第一轮问题"],
    )
