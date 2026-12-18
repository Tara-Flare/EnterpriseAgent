"""API 业务服务：模式映射、资源调用、真实 AgentResult 脱敏转换。"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import httpx

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
    ChatSession,
    run_adaptive,
    run_agentic,
)
from enterpriseagent.api.schemas import (
    ChatResponse,
    CitationResponse,
    ModeInfo,
    ModeName,
    ToolTraceItem,
)
from enterpriseagent.api.sessions import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_IDLE_TTL_SECONDS,
    SessionManager,
    SessionRecord,
)
from enterpriseagent.config import Settings
from enterpriseagent.db.client import MySQLClient
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.schemas.agent import AgentResult
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.tools.business import (
    BusinessIdentityInvalid,
    BusinessIdentityUnavailable,
    BusinessRecordNotFound,
    UserContext,
    load_user_context,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CHUNK_FILES = {
    ChunkStrategy.FIXED_SIZE: PROJECT_ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    ChunkStrategy.MARKDOWN_STRUCTURE: PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_markdown.jsonl",
}


class ApiAuthenticationError(Exception):
    """Bearer 已映射但数据库身份不存在或失效。"""


class InfrastructureError(Exception):
    """基础设施或执行异常；API 层仅返回安全通用错误。"""

    def __init__(self, category: str = "infrastructure_error") -> None:
        super().__init__(category)
        self.category = category


@dataclass(frozen=True)
class ModeConfig:
    name: ModeName
    label: str
    description: str
    execution: Literal["adaptive", "agentic"]
    knowledge_mode: str | None
    enable_evidence_termination: bool = False
    enable_evidence_verifier: bool = False
    enable_planning_optimization: bool = False
    enable_context_resolution: bool = False

    def to_info(self) -> ModeInfo:
        return ModeInfo(
            name=self.name,
            label=self.label,
            description=self.description,
            adaptive=self.execution == "adaptive",
            knowledge_mode=self.knowledge_mode,
            enable_evidence_termination=self.enable_evidence_termination,
            enable_evidence_verifier=self.enable_evidence_verifier,
            enable_planning_optimization=self.enable_planning_optimization,
            enable_context_resolution=self.enable_context_resolution,
        )


MODE_CONFIGS: dict[ModeName, ModeConfig] = {
    ModeName.EFFICIENT: ModeConfig(
        name=ModeName.EFFICIENT,
        label="高效模式",
        description="Adaptive Routing + Naive 知识快速路径，其他优化关闭（对应消融 V1）",
        execution="adaptive",
        knowledge_mode="naive",
    ),
    ModeName.VERIFIED: ModeConfig(
        name=ModeName.VERIFIED,
        label="增强验证模式",
        description="Adaptive Routing、Evidence Termination、Verifier、Planning 与 Context 全部开启（对应消融 V4）",
        execution="adaptive",
        knowledge_mode="naive",
        enable_evidence_termination=True,
        enable_evidence_verifier=True,
        enable_planning_optimization=True,
        enable_context_resolution=True,
    ),
    ModeName.AGENTIC: ModeConfig(
        name=ModeName.AGENTIC,
        label="原始 Agentic 模式",
        description="原始 Agentic 执行路径，所有新增优化关闭",
        execution="agentic",
        knowledge_mode=None,
    ),
}
DEFAULT_MODE = ModeName.EFFICIENT


@dataclass
class ApiResources:
    settings: Settings
    http_client: httpx.Client
    llm_client: LLMClient
    lazy_rag: LazyRAGPipeline
    rag_init_lock: threading.Lock

    def close(self) -> None:
        close = getattr(self.http_client, "close", None)
        if callable(close):
            close()


def build_resources(settings: Settings) -> ApiResources:
    http_client = httpx.Client()
    llm_client = LLMClient(settings=settings)
    lazy_rag = LazyRAGPipeline(
        settings=settings,
        http_client=http_client,
        llm_client=llm_client,
        chunk_files=CHUNK_FILES,
        top_k=settings.final_top_k,
        no_reranker=not settings.use_reranker,
    )
    return ApiResources(
        settings=settings,
        http_client=http_client,
        llm_client=llm_client,
        lazy_rag=lazy_rag,
        rag_init_lock=threading.Lock(),
    )


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, 3)


def build_chat_response(
    result: AgentResult,
    *,
    request_id: str,
    session_id: str | None = None,
) -> ChatResponse:
    """从真实 AgentResult 构造面向客户端的脱敏响应。"""

    citations = [
        CitationResponse(
            label=item.label,
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            title=item.title,
            section=item.section,
            version=item.version,
        )
        for item in result.citations
    ]
    trace_items: list[ToolTraceItem] = []
    for purpose in result.tool_call_purposes:
        if not isinstance(purpose, dict) or not purpose.get("tool_name"):
            continue
        trace_items.append(
            ToolTraceItem(
                tool_name=str(purpose["tool_name"]),
                status=(
                    str(purpose.get("status"))
                    if purpose.get("status") is not None
                    else None
                ),
                purpose=(
                    str(purpose.get("purpose"))
                    if purpose.get("purpose") is not None
                    else None
                ),
            )
        )
    if not trace_items:
        for entry in result.execution_trace:
            if not isinstance(entry, dict):
                continue
            if entry.get("node") not in {"execute_tools", "business"} or not entry.get("tool_name"):
                continue
            trace_items.append(
                ToolTraceItem(
                    tool_name=str(entry["tool_name"]),
                    status=(
                        str(entry.get("status"))
                        if entry.get("status") is not None
                        else None
                    ),
                )
            )
    latencies: dict[str, float] = {}
    for key, raw_value in result.latencies_ms.items():
        value = _finite_float(raw_value)
        if value is not None:
            latencies[str(key)] = value
    return ChatResponse(
        request_id=request_id,
        session_id=session_id,
        status=result.status.value,
        answer=result.answer,
        citations=citations,
        initial_route=result.initial_route,
        final_path=result.final_path,
        tool_trace=trace_items,
        verification_status=result.verification_status,
        token_usage={
            str(key): int(value)
            for key, value in result.token_usage.items()
            if isinstance(value, int) and not isinstance(value, bool)
        },
        token_usage_available={
            str(key): bool(value)
            for key, value in result.token_usage_available.items()
        },
        latencies_ms=latencies,
        tool_call_count=max(0, int(result.tool_call_count or 0)),
        retrieval_count=max(0, int(result.retrieval_count or 0)),
    )


class ApiService:
    """同步 Agent 执行包装；路由层负责放入线程池。"""

    def __init__(
        self,
        resources: ApiResources,
        *,
        session_manager: SessionManager | None = None,
        db_factory: Callable[[], Any] | None = None,
        identity_loader: Callable[[Any, str], UserContext] = load_user_context,
        run_adaptive_fn: Callable[..., AgentResult] = run_adaptive,
        run_agentic_fn: Callable[..., AgentResult] = run_agentic,
        session_factory: Callable[[AgentDependencies, ModeConfig], Any] | None = None,
    ) -> None:
        self.resources = resources
        settings = resources.settings
        self.session_manager = session_manager or SessionManager(
            max_sessions=getattr(settings, "api_max_sessions", DEFAULT_MAX_SESSIONS),
            idle_ttl_seconds=getattr(
                settings,
                "api_session_idle_ttl_seconds",
                DEFAULT_SESSION_IDLE_TTL_SECONDS,
            ),
        )
        self._db_factory = db_factory or (lambda: MySQLClient(settings))
        self._identity_loader = identity_loader
        self._run_adaptive_fn = run_adaptive_fn
        self._run_agentic_fn = run_agentic_fn
        self._session_factory = session_factory or self._default_session

    def close(self) -> None:
        self.session_manager.clear()
        close = getattr(self.resources, "close", None)
        if callable(close):
            close()

    @staticmethod
    def modes() -> list[ModeInfo]:
        return [MODE_CONFIGS[name].to_info() for name in ModeName]

    def _load_user_context(self, db: Any, employee_id: str) -> UserContext:
        try:
            return self._identity_loader(db, employee_id)
        except (BusinessRecordNotFound, BusinessIdentityInvalid) as error:
            raise ApiAuthenticationError("身份无效或已失效") from error
        except BusinessIdentityUnavailable as error:
            raise InfrastructureError("identity_unavailable") from error
        except Exception as error:
            raise InfrastructureError("identity_lookup_failed") from error

    def get_identity(self, employee_id: str) -> UserContext:
        try:
            with self._db_factory() as db:
                return self._load_user_context(db, employee_id)
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            raise InfrastructureError("database_unavailable") from error

    def _deps(
        self,
        db: Any,
        user: UserContext,
        config: ModeConfig,
    ) -> AgentDependencies:
        settings = self.resources.settings
        return AgentDependencies(
            llm_client=self.resources.llm_client,
            rag_pipeline=cast(NaiveRAGPipeline, self.resources.lazy_rag),
            db_client=db,
            user_context=user,
            top_k=settings.final_top_k,
            enable_evidence_termination=config.enable_evidence_termination,
            enable_planning_optimization=config.enable_planning_optimization,
            enable_context_resolution=config.enable_context_resolution,
        )

    def _default_session(
        self,
        deps: AgentDependencies,
        config: ModeConfig,
    ) -> Any:
        if config.execution == "agentic":
            return ChatSession(deps)
        return AdaptiveChatSession(
            deps,
            knowledge_mode=config.knowledge_mode,
            enable_evidence_termination=config.enable_evidence_termination,
            enable_evidence_verifier=config.enable_evidence_verifier,
            enable_planning_optimization=config.enable_planning_optimization,
            enable_context_resolution=config.enable_context_resolution,
        )

    def _call_runner(
        self,
        question: str,
        deps: AgentDependencies,
        config: ModeConfig,
    ) -> AgentResult:
        if config.execution == "agentic":
            return self._run_agentic_fn(question, deps)
        return self._run_adaptive_fn(
            question,
            deps,
            knowledge_mode=config.knowledge_mode,
            enable_evidence_termination=config.enable_evidence_termination,
            enable_evidence_verifier=config.enable_evidence_verifier,
            enable_planning_optimization=config.enable_planning_optimization,
            enable_context_resolution=config.enable_context_resolution,
        )

    def _run_with_rag_guard(self, operation: Callable[[], AgentResult]) -> AgentResult:
        lock = getattr(self.resources, "rag_init_lock", None)
        lazy_rag = getattr(self.resources, "lazy_rag", None)
        sentinel = object()
        pipeline = getattr(lazy_rag, "pipeline", sentinel)
        if lock is None or (pipeline is not sentinel and pipeline is not None):
            return operation()
        with lock:
            if getattr(lazy_rag, "pipeline", sentinel) is None:
                return operation()
        return operation()

    def _attach_init_stats(self, result: AgentResult) -> AgentResult:
        take_init_ms = getattr(self.resources.lazy_rag, "take_init_ms", None)
        if not callable(take_init_ms):
            return result
        try:
            init_ms = float(take_init_ms())
        except (TypeError, ValueError):
            return result
        if init_ms <= 0:
            return result
        return result.model_copy(
            update={
                "cold_start": True,
                "latencies_ms": {
                    **result.latencies_ms,
                    "knowledge_component_init_ms": round(init_ms, 3),
                },
            }
        )

    def chat(
        self,
        question: str,
        mode: ModeName | str,
        employee_id: str,
        request_id: str,
    ) -> AgentResult:
        config = MODE_CONFIGS[ModeName(mode)]
        try:
            with self._db_factory() as db:
                user = self._load_user_context(db, employee_id)
                deps = self._deps(db, user, config)
                result = self._run_with_rag_guard(
                    lambda: self._call_runner(question, deps, config)
                )
            result = self._attach_init_stats(result)
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            logger.warning(
                "api_execution_failed request_id=%s mode=%s category=execution_failed",
                request_id,
                config.name.value,
            )
            raise InfrastructureError("execution_failed") from error
        logger.info(
            "api_chat_completed request_id=%s mode=%s status=%s final_path=%s "
            "tool_calls=%s retrievals=%s total_ms=%s",
            request_id,
            config.name.value,
            result.status.value,
            result.final_path,
            result.tool_call_count,
            result.retrieval_count,
            result.latencies_ms.get("total_ms"),
        )
        return result

    def create_session(
        self,
        mode: ModeName | str,
        employee_id: str,
        request_id: str,
    ) -> SessionRecord:
        config = MODE_CONFIGS[ModeName(mode)]
        try:
            with self._db_factory() as db:
                user = self._load_user_context(db, employee_id)
                deps = self._deps(db, user, config)
                chat_session = self._session_factory(deps, config)
            record = self.session_manager.create(
                owner_employee_id=employee_id,
                mode=config.name,
                chat_session=chat_session,
            )
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            logger.warning(
                "api_session_create_failed request_id=%s mode=%s category=session_create_failed",
                request_id,
                config.name.value,
            )
            raise InfrastructureError("session_create_failed") from error
        logger.info(
            "api_session_created request_id=%s session_id=%s mode=%s",
            request_id,
            record.session_id,
            config.name.value,
        )
        return record

    def ask_session(
        self,
        session_id: str,
        question: str,
        employee_id: str,
        request_id: str,
    ) -> tuple[AgentResult, SessionRecord]:
        record = self.session_manager.get_owned(session_id, employee_id)
        with record.lock:
            record = self.session_manager.acquire_owned(session_id, employee_id)
            try:
                with self._db_factory() as db:
                    record.chat_session.deps = replace(
                        record.chat_session.deps,
                        db_client=db,
                    )
                    result = self._run_with_rag_guard(
                        lambda: record.chat_session.ask(question)
                    )
                result = self._attach_init_stats(result)
            except (ApiAuthenticationError, InfrastructureError):
                raise
            except Exception as error:
                logger.warning(
                    "api_session_message_failed request_id=%s session_id=%s "
                    "category=session_message_failed",
                    request_id,
                    session_id,
                )
                raise InfrastructureError("session_message_failed") from error
            finally:
                self.session_manager.release_owned(session_id, employee_id)
        logger.info(
            "api_session_message_completed request_id=%s session_id=%s "
            "mode=%s status=%s tool_calls=%s retrievals=%s",
            request_id,
            session_id,
            record.mode.value,
            result.status.value,
            result.tool_call_count,
            result.retrieval_count,
        )
        return result, record

    def delete_session(
        self,
        session_id: str,
        employee_id: str,
        request_id: str,
    ) -> None:
        record = self.session_manager.get_owned(session_id, employee_id)
        with record.lock:
            self.session_manager.delete_owned(session_id, employee_id)
        logger.info(
            "api_session_deleted request_id=%s session_id=%s",
            request_id,
            session_id,
        )
