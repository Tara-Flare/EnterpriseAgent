"""API 业务服务：模式映射、资源调用、真实 AgentResult 脱敏转换。"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import httpx
from langgraph.types import Command

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
    ChatSession,
    run_adaptive,
    run_agentic,
)
from enterpriseagent.agent.agentic import (
    AgenticRuntimeContext,
    _initial_agentic_state,
    build_agentic_graph,
    build_agentic_result,
)
from enterpriseagent.agent.checkpoint import open_agent_checkpointer
from enterpriseagent.agent.execution_repository import (
    ExecutionRecord,
    ExecutionStatus,
    open_execution_repository,
)
from enterpriseagent.agent.session import FACT_TTL_SECONDS, SessionSnapshot
from enterpriseagent.agent.session_repository import open_session_repository
from enterpriseagent.agent.state import AgenticState
from enterpriseagent.api.citation_preview import (
    CitationPreviewStore,
    build_citation_preview,
)
from enterpriseagent.api.schemas import (
    AgentDiagnostics,
    ChatResponse,
    CitationPreviewResponse,
    CitationResponse,
    EvidenceGainDiagnostics,
    EvidenceStatsDiagnostics,
    ExecutionResponse,
    ModeInfo,
    ModeName,
    ReadinessComponentStatus,
    ReadinessOverallStatus,
    ReadinessResponse,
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
from enterpriseagent.events import (
    EventSink,
    EventType,
    emit_control_terminal,
    emit_error_terminal,
    emit_event,
    emit_started,
    final_payload_from_response,
)
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.knowledge_sources import parse_docling_chunk_files
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.request_control import (
    RequestCancelledError,
    RequestControl,
    RequestControlError,
    check_request_control,
)
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
    ToolName,
)
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.tools.business import (
    BusinessIdentityInvalid,
    BusinessIdentityUnavailable,
    BusinessRecordNotFound,
    UserContext,
    assert_employee_access,
    load_user_context,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
READINESS_PROBE_TIMEOUT_SECONDS = 2.0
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


class ExecutionNotFoundError(Exception):
    """Execution 不存在。"""


class ExecutionAccessDeniedError(Exception):
    """Execution 不属于当前可信员工。"""


class ExecutionStateError(Exception):
    """Execution 当前生命周期状态不允许该操作。"""


@dataclass
class ExecutionOutcome:
    """Execution 元数据与可选最终 AgentResult。"""

    record: ExecutionRecord
    result: AgentResult | None = None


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
        description=(
            "Adaptive Routing + Naive 知识快速路径 + 多轮上下文继承，"
            "其他优化关闭（历史消融 V1 配置保持不变）"
        ),
        execution="adaptive",
        knowledge_mode="naive",
        enable_context_resolution=True,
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


def _safe_close_resource(name: str, resource: Any) -> None:
    """隔离单个资源关闭异常，避免影响其余资源释放。"""

    close = getattr(resource, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as error:  # noqa: BLE001 - 关闭阶段必须继续释放其他资源
        logger.warning(
            "resource_close_failed resource=%s category=%s",
            name,
            type(error).__name__,
        )


@dataclass
class ApiResources:
    settings: Settings
    http_client: httpx.Client
    llm_client: LLMClient
    lazy_rag: LazyRAGPipeline
    rag_init_lock: threading.Lock
    checkpointer: Any | None = None
    session_repository: Any | None = None
    execution_repository: Any | None = None
    execution_node_hook: Any | None = None
    # 资源所有权标记：默认关闭，显式设为 False 时由外部调用方负责释放。
    owns_http_client: bool = True
    owns_llm_client: bool = True
    owns_lazy_rag: bool = True
    owns_checkpointer: bool = True
    owns_session_repository: bool = True
    owns_execution_repository: bool = True
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        """幂等关闭所有自有资源；单个资源失败不影响其他资源释放。"""

        if self._closed:
            return
        self._closed = True
        targets = (
            ("lazy_rag", self.lazy_rag, self.owns_lazy_rag),
            ("llm_client", self.llm_client, self.owns_llm_client),
            ("http_client", self.http_client, self.owns_http_client),
            (
                "execution_repository",
                self.execution_repository,
                self.owns_execution_repository,
            ),
            (
                "session_repository",
                self.session_repository,
                self.owns_session_repository,
            ),
            ("checkpointer", self.checkpointer, self.owns_checkpointer),
        )
        closed_ids: set[int] = set()
        for name, resource, owned in targets:
            if not owned or resource is None:
                continue
            identity = id(resource)
            if identity in closed_ids:
                continue
            closed_ids.add(identity)
            _safe_close_resource(name, resource)
        logger.debug("api_resources_closed")


def build_resources(settings: Settings) -> ApiResources:
    created: list[tuple[str, Any]] = []
    try:
        checkpointer = open_agent_checkpointer(settings)
        created.append(("checkpointer", checkpointer))
        session_repository = open_session_repository(settings)
        created.append(("session_repository", session_repository))
        execution_repository = open_execution_repository(settings)
        created.append(("execution_repository", execution_repository))
        http_client = httpx.Client()
        created.append(("http_client", http_client))
        llm_client = LLMClient(settings=settings)
        created.append(("llm_client", llm_client))
        lazy_rag = LazyRAGPipeline(
            settings=settings,
            http_client=http_client,
            llm_client=llm_client,
            chunk_files=CHUNK_FILES,
            docling_chunk_files=parse_docling_chunk_files(
                getattr(settings, "docling_chunk_files", None)
            ),
            top_k=settings.final_top_k,
            no_reranker=not settings.use_reranker,
        )
        created.append(("lazy_rag", lazy_rag))
    except Exception:
        for name, resource in reversed(created):
            _safe_close_resource(name, resource)
        raise
    return ApiResources(
        settings=settings,
        http_client=http_client,
        llm_client=llm_client,
        lazy_rag=lazy_rag,
        rag_init_lock=threading.Lock(),
        checkpointer=checkpointer,
        session_repository=session_repository,
        execution_repository=execution_repository,
    )


def _bounded_probe_timeout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return READINESS_PROBE_TIMEOUT_SECONDS
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return READINESS_PROBE_TIMEOUT_SECONDS
    return min(number, READINESS_PROBE_TIMEOUT_SECONDS)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, 3)


_SAFE_TOOL_NAMES: frozenset[str] = frozenset(item.value for item in ToolName)
_SAFE_TOOL_STATUSES: frozenset[str] = frozenset(
    {
        "success",
        "error",
        "permission_denied",
        "not_found",
        "clarification_required",
        "budget_exhausted",
        "unsupported",
        "partial_evidence",
        "skipped",
        "duplicate_skipped",
        "unknown_tool",
        "ambiguous_year",
        "invalid_tool_arguments",
        "planned",
    }
)
_SAFE_TOOL_PURPOSE_TEXTS: frozenset[str] = frozenset(
    {
        "获取年假余额",
        "获取指定年份年假余额",
        "获取员工个人信息、职级或部门",
        "获取请假记录及审批状态",
        "获取报销记录、金额与费用类别",
        "获取报销审批记录、状态、意见与金额",
        "检索与当前问题相关的制度规则或金额标准",
        "调用业务工具获取必要事实",
    }
)
_CANONICAL_TOOL_PURPOSES: dict[str, str] = {
    ToolName.SEARCH_KNOWLEDGE.value: "检索与当前问题相关的制度规则或金额标准",
    ToolName.GET_EMPLOYEE_PROFILE.value: "获取员工个人信息、职级或部门",
    ToolName.GET_LEAVE_BALANCE.value: "获取指定年份年假余额",
    ToolName.GET_LEAVE_RECORDS.value: "获取请假记录及审批状态",
    ToolName.GET_EXPENSE_CLAIMS.value: "获取报销记录、金额与费用类别",
    ToolName.GET_APPROVAL_STATUS.value: "获取报销审批记录、状态、意见与金额",
}
_SAFE_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"passed", "skipped", "repaired", "blocked", "uncertain", "error"}
)
_SAFE_TERMINATION_REASONS: frozenset[str] = frozenset(
    {
        "budget_exhausted",
        "error",
        "no_new_evidence",
        "permission_denied",
        "not_found",
        "unsupported",
        "clarification_required",
        "evidence_sufficient",
        "model_finished",
        "insufficient_evidence",
        "missing_required_facts",
        "required_facts_satisfied",
        "cancelled",
        "deadline_exceeded",
    }
)
_EVIDENCE_STATS_FIELDS: tuple[str, ...] = (
    "retrieved_knowledge_chunks",
    "context_knowledge_chunks",
    "dropped_knowledge_chunks",
    "retrieved_business_evidence",
    "context_business_evidence",
    "dropped_business_evidence",
    "cited_knowledge_chunks",
    "cited_business_sources",
)
_EVIDENCE_GAIN_FIELDS: tuple[str, ...] = (
    "knowledge_retrieval_attempts",
    "new_chunks",
    "duplicate_chunks",
    "suppressed_retrieval_count",
    "business_new_facts",
    "business_duplicate_facts",
    "business_failed_queries",
)


def _safe_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _safe_non_negative_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return round(number, 3)


def _safe_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _safe_termination_reason(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in _SAFE_TERMINATION_REASONS else None


def _safe_tool_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in _SAFE_TOOL_STATUSES else None


def _safe_tool_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in _SAFE_TOOL_NAMES else None


def _safe_tool_purpose(tool_name: str, raw_purpose: Any) -> str | None:
    if isinstance(raw_purpose, str) and raw_purpose in _SAFE_TOOL_PURPOSE_TEXTS:
        return raw_purpose
    return _CANONICAL_TOOL_PURPOSES.get(tool_name)


def _safe_evidence_stats(raw: Any) -> EvidenceStatsDiagnostics | None:
    if not isinstance(raw, dict):
        return None
    values = {field: _safe_count(raw.get(field)) for field in _EVIDENCE_STATS_FIELDS}
    if not any(value is not None for value in values.values()):
        return None
    return EvidenceStatsDiagnostics(**values)


def _safe_evidence_gain(raw: Any) -> EvidenceGainDiagnostics | None:
    if not isinstance(raw, dict):
        return None
    totals = raw.get("totals")
    if not isinstance(totals, dict):
        return None
    values = {field: _safe_count(totals.get(field)) for field in _EVIDENCE_GAIN_FIELDS}
    if not any(value is not None for value in values.values()):
        return None
    return EvidenceGainDiagnostics(**values)


def _safe_verification_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in _SAFE_VERIFICATION_STATUSES else None


def build_agent_diagnostics(result: AgentResult) -> AgentDiagnostics:
    """从 AgentResult 构造显式白名单安全诊断，不整体透传内部对象。"""

    verifier_enabled = _safe_verification_status(
        getattr(result, "verification_status", None)
    ) is not None
    return AgentDiagnostics(
        iterations=_safe_count(getattr(result, "iterations", None)),
        router_calls=_safe_count(getattr(result, "router_calls", None)),
        router_latency_ms=_safe_non_negative_float(
            getattr(result, "router_latency_ms", None)
        ),
        termination_reason=_safe_termination_reason(
            getattr(result, "termination_reason", None)
        ),
        early_termination_triggered=_safe_bool(
            getattr(result, "early_termination_triggered", None)
        ),
        repeated_retrieval_count=_safe_count(
            getattr(result, "repeated_retrieval_count", None)
        ),
        no_progress_count=_safe_count(getattr(result, "no_progress_count", None)),
        requested_tool_call_count=_safe_count(
            getattr(result, "requested_tool_call_count", None)
        ),
        executed_tool_call_count=_safe_count(
            getattr(result, "executed_tool_call_count", None)
        ),
        skipped_tool_call_count=_safe_count(
            getattr(result, "skipped_tool_call_count", None)
        ),
        duplicate_tool_call_count=_safe_count(
            getattr(result, "duplicate_tool_call_count", None)
        ),
        requested_retrieval_count=_safe_count(
            getattr(result, "requested_retrieval_count", None)
        ),
        verifier_calls=(
            _safe_count(getattr(result, "verifier_calls", None))
            if verifier_enabled
            else None
        ),
        verifier_latency_ms=(
            _safe_non_negative_float(getattr(result, "verifier_latency_ms", None))
            if verifier_enabled
            else None
        ),
        contradiction_count=(
            _safe_count(getattr(result, "contradiction_count", None))
            if verifier_enabled
            else None
        ),
        unsupported_claim_count=(
            _safe_count(getattr(result, "unsupported_claim_count", None))
            if verifier_enabled
            else None
        ),
        repair_attempted=(
            _safe_bool(getattr(result, "repair_attempted", None))
            if verifier_enabled
            else None
        ),
        repair_success=(
            _safe_bool(getattr(result, "repair_success", None))
            if verifier_enabled
            else None
        ),
        evidence_stats=_safe_evidence_stats(getattr(result, "evidence_stats", None)),
        evidence_gain=_safe_evidence_gain(getattr(result, "evidence_gain", None)),
    )


def build_chat_response(
    result: AgentResult,
    *,
    request_id: str,
    session_id: str | None = None,
    citation_store: CitationPreviewStore | None = None,
    owner_employee_id: str | None = None,
) -> ChatResponse:
    """从真实 AgentResult 构造面向客户端的脱敏响应。"""

    citation_ids: list[str | None] = [None for _ in result.citations]
    if citation_store is not None and owner_employee_id:
        registered = citation_store.register(
            result.citations,
            owner_employee_id=owner_employee_id,
            request_id=request_id,
            session_id=session_id,
            answer=result.answer,
        )
        citation_ids = list(registered)
    citations = [
        CitationResponse(
            citation_id=(
                citation_ids[index] if index < len(citation_ids) else None
            ),
            label=item.label,
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            title=item.title,
            section=item.section,
            version=item.version,
            source_format=item.source_format,
            page_numbers=list(item.page_numbers),
            sheet_name=item.sheet_name,
            cell_range=item.cell_range,
            provenance=list(item.provenance),
            source_file_id=item.source_file_id,
        )
        for index, item in enumerate(result.citations)
    ]
    trace_items: list[ToolTraceItem] = []
    for purpose in result.tool_call_purposes:
        if not isinstance(purpose, dict):
            continue
        tool_name = _safe_tool_name(purpose.get("tool_name"))
        if tool_name is None:
            continue
        trace_items.append(
            ToolTraceItem(
                tool_name=tool_name,
                status=_safe_tool_status(purpose.get("status")),
                purpose=_safe_tool_purpose(tool_name, purpose.get("purpose")),
            )
        )
    if not trace_items:
        for entry in result.execution_trace:
            if not isinstance(entry, dict):
                continue
            if entry.get("node") not in {"execute_tools", "business"}:
                continue
            tool_name = _safe_tool_name(entry.get("tool_name"))
            if tool_name is None:
                continue
            trace_items.append(
                ToolTraceItem(
                    tool_name=tool_name,
                    status=_safe_tool_status(entry.get("status")),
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
        verification_status=_safe_verification_status(result.verification_status),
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
        tool_call_count=_safe_count(result.tool_call_count) or 0,
        retrieval_count=_safe_count(result.retrieval_count) or 0,
        agent_diagnostics=build_agent_diagnostics(result),
    )


def build_execution_response(
    record: ExecutionRecord,
    result: AgentResult | None,
    *,
    citation_store: CitationPreviewStore | None = None,
    owner_employee_id: str | None = None,
) -> ExecutionResponse:
    """构造 Execution API 安全响应；不返回原始 State、工具结果或异常堆栈。"""

    confirmation_required = (
        record.execution_status is ExecutionStatus.WAITING_CONFIRMATION
    )
    if result is None:
        return ExecutionResponse(
            execution_id=record.execution_id,
            thread_id=record.thread_id,
            session_id=record.session_id,
            execution_status=record.execution_status.value,
            agent_status=record.agent_status,
            request_id=record.request_id,
            error_summary=record.error_summary,
            confirmation_required=confirmation_required,
            confirmation_prompt=record.confirmation_prompt,
        )
    chat = build_chat_response(
        result,
        request_id=record.request_id or "",
        session_id=record.session_id,
        citation_store=citation_store,
        owner_employee_id=owner_employee_id,
    )
    return ExecutionResponse(
        execution_id=record.execution_id,
        thread_id=record.thread_id,
        session_id=record.session_id,
        execution_status=record.execution_status.value,
        agent_status=result.status.value,
        request_id=record.request_id,
        error_summary=record.error_summary,
        confirmation_required=confirmation_required,
        confirmation_prompt=record.confirmation_prompt,
        answer=chat.answer,
        citations=chat.citations,
        tool_trace=chat.tool_trace,
        verification_status=chat.verification_status,
        token_usage=chat.token_usage,
        token_usage_available=chat.token_usage_available,
        latencies_ms=chat.latencies_ms,
        tool_call_count=chat.tool_call_count,
        retrieval_count=chat.retrieval_count,
        agent_diagnostics=chat.agent_diagnostics,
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
        readiness_mysql_factory: Callable[[], Any] | None = None,
        readiness_qdrant_client_factory: Callable[[], Any] | None = None,
        execution_node_hook: Callable[[str, AgenticState], None] | None = None,
        citation_store: CitationPreviewStore | None = None,
        preview_builder: Callable[..., Any] | None = None,
    ) -> None:
        self.resources = resources
        settings = resources.settings
        self.citation_store = citation_store or CitationPreviewStore(
            ttl_seconds=getattr(
                settings,
                "citation_preview_ttl_seconds",
                3600.0,
            ),
            max_entries=getattr(
                settings,
                "citation_preview_max_entries",
                2048,
            ),
        )
        self._preview_builder = preview_builder or build_citation_preview
        repository_resource = getattr(resources, "session_repository", None)
        repository = getattr(
            repository_resource,
            "repository",
            repository_resource,
        )
        if session_manager is None:
            self.session_manager = SessionManager(
                max_sessions=getattr(
                    settings,
                    "api_max_sessions",
                    DEFAULT_MAX_SESSIONS,
                ),
                idle_ttl_seconds=getattr(
                    settings,
                    "api_session_idle_ttl_seconds",
                    DEFAULT_SESSION_IDLE_TTL_SECONDS,
                ),
                repository=repository,
                session_restorer=self._restore_chat_session,
            )
        else:
            self.session_manager = session_manager
        self._db_factory = db_factory or (lambda: MySQLClient(settings))
        self._identity_loader = identity_loader
        self._run_adaptive_fn = run_adaptive_fn
        self._run_agentic_fn = run_agentic_fn
        self._session_factory = session_factory or self._default_session
        self._readiness_mysql_factory = (
            readiness_mysql_factory or self._default_readiness_mysql_client
        )
        self._readiness_qdrant_client_factory = (
            readiness_qdrant_client_factory
            or self._default_readiness_qdrant_client
        )
        execution_resource = getattr(resources, "execution_repository", None)
        self._execution_repository = getattr(
            execution_resource,
            "repository",
            execution_resource,
        )
        checkpointer_resource = getattr(resources, "checkpointer", None)
        self._checkpointer_saver = getattr(checkpointer_resource, "saver", None)
        if (
            self._checkpointer_saver is None
            and checkpointer_resource is not None
            and callable(getattr(checkpointer_resource, "get_tuple", None))
        ):
            self._checkpointer_saver = checkpointer_resource
        if execution_node_hook is None:
            execution_node_hook = getattr(resources, "execution_node_hook", None)
        self._execution_node_hook = execution_node_hook
        self._execution_locks_guard = threading.Lock()
        self._execution_locks: dict[str, threading.Lock] = {}

    def close(self) -> None:
        try:
            self.session_manager.clear()
        except Exception as error:  # noqa: BLE001 - 清理失败不得阻止资源关闭
            logger.warning(
                "api_session_manager_close_failed category=%s",
                type(error).__name__,
            )
        try:
            self.citation_store.clear()
        except Exception as error:  # noqa: BLE001 - 清理失败不得阻止资源关闭
            logger.warning(
                "api_citation_store_close_failed category=%s",
                type(error).__name__,
            )
        close = getattr(self.resources, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:  # noqa: BLE001 - 关闭阶段统一记录并隔离
                logger.warning(
                    "api_resources_close_failed category=%s",
                    type(error).__name__,
                )

    @staticmethod
    def modes() -> list[ModeInfo]:
        return [MODE_CONFIGS[name].to_info() for name in ModeName]

    def _open_db(self, request_control: RequestControl | None = None) -> Any:
        db = self._db_factory()
        if request_control is not None and hasattr(db, "request_control"):
            try:
                db.request_control = request_control
            except Exception as error:  # noqa: BLE001 - 测试/外部 DB 实现可能只读
                logger.debug(
                    "api_db_control_bind_failed category=%s",
                    type(error).__name__,
                )
        return db

    @staticmethod
    def _control_abort_result(
        question: str,
        error: RequestControlError,
        *,
        request_control: RequestControl | None = None,
        intent: AgentIntent = AgentIntent.AGENTIC,
    ) -> AgentResult:
        cancelled = isinstance(error, RequestCancelledError)
        status = (
            AgentStatus.CANCELLED
            if cancelled
            else AgentStatus.DEADLINE_EXCEEDED
        )
        code = "request_cancelled" if cancelled else "request_deadline_exceeded"
        answer = "请求已取消。" if cancelled else "请求处理超时，请稍后重试。"
        termination_reason = "cancelled" if cancelled else "deadline_exceeded"
        elapsed_ms = (
            round(request_control.elapsed_seconds() * 1000, 3)
            if request_control is not None
            else 0.0
        )
        return AgentResult(
            status=status,
            question=question.strip() or "request",
            intent=intent,
            answer=answer,
            routing_mode="none",
            token_usage={},
            token_usage_available={},
            latencies_ms={"total_ms": elapsed_ms},
            execution_trace=[
                {
                    "node": "request_control",
                    "status": status.value,
                    "error": code,
                    "elapsed_ms": elapsed_ms,
                }
            ],
            error=code,
            termination_reason=termination_reason,
        )

    def _execution_abort_outcome(
        self,
        record: ExecutionRecord | None,
        *,
        question: str,
        error: RequestControlError,
        request_control: RequestControl | None,
        owner_employee_id: str,
        session_id: str | None,
        request_id: str | None,
        event_sink: EventSink | None = None,
    ) -> ExecutionOutcome:
        emit_control_terminal(event_sink, error)
        if record is None:
            record = self._new_execution_record(
                owner_employee_id=owner_employee_id,
                session_id=session_id,
                request_id=request_id,
                identity_fingerprint=None,
            )
        result = self._control_abort_result(
            question,
            error,
            request_control=request_control,
            intent=AgentIntent.AGENTIC,
        )
        record = self._update_execution_record(
            record,
            execution_status=(
                ExecutionStatus.CANCELLED
                if isinstance(error, RequestCancelledError)
                else ExecutionStatus.FAILED
            ),
            agent_status=result.status.value,
            error_summary=result.error,
            confirmation_prompt=None,
        )
        return ExecutionOutcome(record, result)

    def _load_user_context(
        self,
        db: Any,
        employee_id: str,
        request_control: RequestControl | None = None,
    ) -> UserContext:
        check_request_control(request_control)
        try:
            user = self._identity_loader(db, employee_id)
        except RequestControlError:
            raise
        except (BusinessRecordNotFound, BusinessIdentityInvalid) as error:
            raise ApiAuthenticationError("身份无效或已失效") from error
        except BusinessIdentityUnavailable as error:
            raise InfrastructureError("identity_unavailable") from error
        except Exception as error:
            raise InfrastructureError("identity_lookup_failed") from error
        check_request_control(request_control)
        return user

    def _default_readiness_mysql_client(self) -> Any:
        settings = self.resources.settings
        timeout = _bounded_probe_timeout(
            getattr(settings, "mysql_connect_timeout", None)
        )
        if hasattr(settings, "model_copy"):
            settings = settings.model_copy(
                update={"mysql_connect_timeout": timeout}
            )
        return MySQLClient(settings)

    def _default_readiness_qdrant_client(self) -> Any:
        settings = self.resources.settings
        timeout = _bounded_probe_timeout(getattr(settings, "qdrant_timeout", None))
        if hasattr(settings, "model_copy"):
            settings = settings.model_copy(update={"qdrant_timeout": timeout})
        from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore

        return QdrantVectorStore(settings).client

    @staticmethod
    def _close_readiness_resource(resource: Any) -> None:
        close = getattr(resource, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - 探针清理失败不影响只读状态
                return

    def _probe_mysql_readiness(self) -> ReadinessComponentStatus:
        client: Any = None
        ready = False
        try:
            client = self._readiness_mysql_factory()
            with client as db:
                row = db.fetch_one("SELECT 1 AS ok")
            ready = isinstance(row, dict) and row.get("ok") == 1
        except Exception:  # noqa: BLE001 - 依赖失败必须转为有限状态，不泄露异常
            ready = False
        finally:
            if client is not None:
                self._close_readiness_resource(client)
        return (
            ReadinessComponentStatus.READY
            if ready
            else ReadinessComponentStatus.UNAVAILABLE
        )

    def _probe_qdrant_readiness(self) -> ReadinessComponentStatus:
        from enterpriseagent.rag.knowledge_sources import resolve_knowledge_strategies
        from enterpriseagent.rag.retrieval.qdrant_index import (
            COLLECTION_NAMES,
            DOCLING_COLLECTION_NAME,
        )
        from enterpriseagent.schemas.chunk import ChunkStrategy

        client: Any = None
        ready = False
        try:
            settings = getattr(self.resources, "settings", None)
            knowledge_source = getattr(settings, "knowledge_source", "markdown")
            strategies = resolve_knowledge_strategies(str(knowledge_source))
            required: set[str] = set()
            for strategy in strategies:
                if strategy == ChunkStrategy.DOCLING_HYBRID:
                    configured = getattr(settings, "docling_collection_name", None)
                    docling_name = (
                        configured.strip()
                        if isinstance(configured, str) and configured.strip()
                        else DOCLING_COLLECTION_NAME
                    )
                    required.add(docling_name)
                else:
                    required.add(str(COLLECTION_NAMES[strategy]))
            client = self._readiness_qdrant_client_factory()
            listed = client.get_collections()
            collections = getattr(listed, "collections", None) or []
            names = {str(getattr(item, "name", "")) for item in collections}
            if required and required.issubset(names):
                for name in sorted(required):
                    if client.get_collection(name) is None:
                        break
                else:
                    ready = True
        except Exception:  # noqa: BLE001 - 依赖失败必须转为有限状态，不泄露异常
            ready = False
        finally:
            if client is not None:
                self._close_readiness_resource(client)
        return (
            ReadinessComponentStatus.READY
            if ready
            else ReadinessComponentStatus.UNAVAILABLE
        )

    def _probe_llm_configuration(self) -> ReadinessComponentStatus:
        settings = getattr(self.resources, "settings", None)
        if settings is None:
            return ReadinessComponentStatus.UNAVAILABLE
        try:
            raw_key = getattr(settings, "llm_api_key", None)
            secret = (
                raw_key.get_secret_value()
                if hasattr(raw_key, "get_secret_value")
                else raw_key
            )
            base_url = getattr(settings, "llm_base_url", None)
            model = getattr(settings, "llm_model", None)
            ready = (
                isinstance(secret, str)
                and bool(secret.strip())
                and isinstance(base_url, str)
                and base_url.strip().startswith(("http://", "https://"))
                and isinstance(model, str)
                and bool(model.strip())
            )
        except Exception:  # noqa: BLE001 - 配置读取失败仅标记不可用
            ready = False
        return (
            ReadinessComponentStatus.READY
            if ready
            else ReadinessComponentStatus.UNAVAILABLE
        )

    @staticmethod
    def _safe_readiness_probe(
        probe: Callable[[], ReadinessComponentStatus],
    ) -> ReadinessComponentStatus:
        try:
            status = probe()
        except Exception:  # noqa: BLE001 - 单依赖异常不得丢失其他依赖状态
            return ReadinessComponentStatus.UNAVAILABLE
        return (
            status
            if isinstance(status, ReadinessComponentStatus)
            else ReadinessComponentStatus.UNAVAILABLE
        )

    def get_readiness(self, request_id: str = "") -> ReadinessResponse:
        """只读检查依赖就绪状态；不调用 LLM、不写库、不触发检索。"""

        mysql = self._safe_readiness_probe(self._probe_mysql_readiness)
        qdrant = self._safe_readiness_probe(self._probe_qdrant_readiness)
        llm_configuration = self._safe_readiness_probe(
            self._probe_llm_configuration
        )
        components = (mysql, qdrant, llm_configuration)
        ready_count = sum(
            1 for item in components if item is ReadinessComponentStatus.READY
        )
        if ready_count == len(components):
            overall = ReadinessOverallStatus.READY
        elif ready_count == 0:
            overall = ReadinessOverallStatus.UNAVAILABLE
        else:
            overall = ReadinessOverallStatus.DEGRADED
        logger.info(
            "api_readiness_checked request_id=%s overall=%s mysql=%s qdrant=%s "
            "llm_configuration=%s",
            request_id,
            overall.value,
            mysql.value,
            qdrant.value,
            llm_configuration.value,
        )
        return ReadinessResponse(
            api="ready",
            mysql=mysql,
            qdrant=qdrant,
            llm_configuration=llm_configuration,
            overall=overall,
        )

    def get_identity(self, employee_id: str) -> UserContext:
        try:
            with self._db_factory() as db:
                return self._load_user_context(db, employee_id)
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            raise InfrastructureError("database_unavailable") from error

    def get_citation_preview(
        self,
        citation_id: str,
        employee_id: str,
        request_id: str = "",
    ) -> CitationPreviewResponse:
        """重新校验身份/归属/文档/证据并返回引用原文预览。"""

        try:
            with self._db_factory() as db:
                user = self._load_user_context(db, employee_id)
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            raise InfrastructureError("database_unavailable") from error
        entry = self.citation_store.resolve(citation_id, employee_id)
        logger.info(
            "api_citation_preview request_id=%s citation_id=%s document_id=%s",
            request_id,
            citation_id,
            entry.citation.document_id,
        )
        return cast(
            CitationPreviewResponse,
            self._preview_builder(
                entry,
                user=user,
                settings=self.resources.settings,
            ),
        )

    def validate_session_access(self, session_id: str, employee_id: str) -> Any:
        """SSE 流开始前校验会话存在性与所有者权限。"""

        return self.session_manager.get_owned(session_id, employee_id)

    def _deps(
        self,
        db: Any,
        user: UserContext,
        config: ModeConfig,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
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
            request_control=request_control,
            event_sink=event_sink,
        )

    def _restore_chat_session(self, snapshot: SessionSnapshot) -> Any:
        """恢复会话：重新加载可信身份、重建运行时依赖并复核证据。"""

        try:
            config = MODE_CONFIGS[ModeName(snapshot.mode)]
        except (KeyError, ValueError) as error:
            raise InfrastructureError("session_restore_invalid_mode") from error
        try:
            with self._db_factory() as db:
                user = self._load_user_context(db, snapshot.owner_employee_id)
                deps = self._deps(db, user, config)
                chat_session = self._session_factory(deps, config)
                restore = getattr(chat_session, "restore_snapshot", None)
                if callable(restore):
                    restore(snapshot)
                validate = getattr(chat_session, "validate_restored_state", None)
                if callable(validate):
                    validate()
            return chat_session
        except (ApiAuthenticationError, InfrastructureError):
            raise
        except Exception as error:
            logger.warning(
                "api_session_restore_failed session_id=%s category=session_restore_failed",
                snapshot.session_id,
            )
            raise InfrastructureError("session_restore_failed") from error

    def _execution_enabled(self) -> bool:
        return (
            self._checkpointer_saver is not None
            and self._execution_repository is not None
        )

    def _execution_lock(self, execution_id: str) -> threading.Lock:
        with self._execution_locks_guard:
            lock = self._execution_locks.get(execution_id)
            if lock is None:
                lock = threading.Lock()
                self._execution_locks[execution_id] = lock
            return lock

    @staticmethod
    def _identity_fingerprint(user: UserContext) -> str:
        role = getattr(user.role, "value", user.role)
        department = getattr(user.department, "value", user.department)
        return f"{role}:{department or ''}"

    @contextmanager
    def _execution_session_context(
        self,
        session_id: str | None,
        employee_id: str,
    ):
        if session_id is None:
            yield None
            return
        record = self.session_manager.get_owned(session_id, employee_id)
        with record.lock:
            record = self.session_manager.acquire_owned(session_id, employee_id)
            try:
                yield record
            finally:
                self.session_manager.release_owned(session_id, employee_id)

    def _new_execution_record(
        self,
        *,
        owner_employee_id: str,
        session_id: str | None,
        request_id: str | None,
        identity_fingerprint: str | None,
    ) -> ExecutionRecord:
        now = time.time()
        execution_id = f"exec_{uuid.uuid4().hex}"
        record = ExecutionRecord(
            execution_id=execution_id,
            session_id=session_id,
            owner_employee_id=owner_employee_id,
            thread_id=execution_id,
            execution_status=ExecutionStatus.RUNNING,
            request_id=request_id,
            identity_fingerprint=identity_fingerprint,
            created_at=now,
            updated_at=now,
        )
        self._execution_repository.create(record)
        return record

    def _update_execution_record(
        self,
        record: ExecutionRecord,
        **updates: Any,
    ) -> ExecutionRecord:
        updated = record.model_copy(
            update={**updates, "updated_at": time.time()}
        )
        self._execution_repository.update(updated)
        return updated

    def _load_execution_owned(
        self,
        execution_id: str,
        employee_id: str,
    ) -> ExecutionRecord:
        if not self._execution_enabled():
            raise InfrastructureError("execution_persistence_unavailable")
        record = self._execution_repository.get(execution_id)
        if record is None:
            raise ExecutionNotFoundError("执行任务不存在")
        if record.owner_employee_id != employee_id:
            raise ExecutionAccessDeniedError("无权访问该执行任务")
        return record

    @staticmethod
    def _confirmation_prompt(final: dict[str, Any]) -> str:
        interrupts = final.get("__interrupt__") or ()
        if interrupts:
            value = getattr(interrupts[0], "value", None)
            if isinstance(value, dict):
                message = value.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()[:300]
        return "需要人工确认后继续执行。"

    @staticmethod
    def _validate_execution_state_evidence(
        values: dict[str, Any],
        db: Any,
        user: UserContext,
        request_control: RequestControl | None = None,
    ) -> bool:
        check_request_control(request_control)
        now = time.time()
        evidence_items = values.get("business_evidence", []) or []
        for evidence in evidence_items:
            check_request_control(request_control)
            if not isinstance(evidence, dict):
                continue
            if evidence.get("status") != AgentStatus.SUCCESS.value:
                continue
            captured_at = evidence.get("captured_at")
            if captured_at is not None:
                if isinstance(captured_at, bool) or not isinstance(
                    captured_at, (int, float)
                ):
                    return False
                if now - float(captured_at) > FACT_TTL_SECONDS:
                    return False
            targets = ChatSession._evidence_targets(evidence)
            if not targets:
                return False
            for target in targets:
                check_request_control(request_control)
                try:
                    assert_employee_access(
                        db,
                        user,
                        target,
                        request_control=request_control,
                    )
                except RequestControlError:
                    raise
                except Exception:  # noqa: BLE001 - 权限无法确认时拒绝恢复
                    return False
        check_request_control(request_control)
        return True

    def _completed_execution_outcome(
        self,
        record: ExecutionRecord,
        employee_id: str,
    ) -> ExecutionOutcome:
        session_has_committed = record.session_committed
        if record.session_id is not None:
            session_record = self.session_manager.get_owned(
                record.session_id,
                employee_id,
            )
            session_has_committed = record.execution_id in getattr(
                session_record.chat_session,
                "committed_execution_ids",
                set(),
            )
        with self._db_factory() as db:
            user = self._load_user_context(db, employee_id)
            if (
                record.identity_fingerprint
                and self._identity_fingerprint(user) != record.identity_fingerprint
            ):
                record = self._update_execution_record(
                    record,
                    execution_status=ExecutionStatus.FAILED,
                    agent_status="error",
                    error_summary="identity_changed",
                )
                return ExecutionOutcome(record, None)
            config = MODE_CONFIGS[ModeName.AGENTIC]
            deps = self._deps(db, user, config)
            compiled = build_agentic_graph(checkpointer=self._checkpointer_saver)
            snapshot = compiled.get_state(
                {"configurable": {"thread_id": record.thread_id}}
            )
            values = dict(snapshot.values or {})
            if not values:
                return ExecutionOutcome(record, None)
            if (
                record.session_id is not None
                and not session_has_committed
                and not self._validate_execution_state_evidence(values, db, user)
            ):
                record = self._update_execution_record(
                    record,
                    execution_status=ExecutionStatus.FAILED,
                    agent_status="error",
                    error_summary="restored_evidence_invalid",
                )
                return ExecutionOutcome(record, None)
            question = str(values.get("question") or "")
            result = build_agentic_result(values, question, deps)
        committed = record.session_committed
        if record.session_id is not None:
            if session_has_committed:
                committed = True
            else:
                with self._execution_session_context(
                    record.session_id,
                    employee_id,
                ) as session_record:
                    if session_record is not None:
                        result, _ = session_record.chat_session.commit_result(
                            question,
                            result,
                            execution_id=record.execution_id,
                        )
                        committed = record.execution_id in (
                            session_record.chat_session.committed_execution_ids
                        )
        if committed != record.session_committed:
            record = self._update_execution_record(
                record,
                session_committed=committed,
            )
        return ExecutionOutcome(record, result)

    def _continue_execution(
        self,
        record: ExecutionRecord,
        employee_id: str,
        request_id: str,
        *,
        use_resume_command: bool,
        resume_value: Any,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> ExecutionOutcome:
        emit_started(event_sink, mode="agentic", path="execution")
        if request_control is not None:
            try:
                request_control.check()
            except RequestControlError as error:
                return self._execution_abort_outcome(
                    record,
                    question="",
                    error=error,
                    request_control=request_control,
                    owner_employee_id=employee_id,
                    session_id=record.session_id,
                    request_id=request_id,
                    event_sink=event_sink,
                )
        final_record: ExecutionRecord | None = None
        final_result: AgentResult | None = None
        pending_updates: dict[str, Any] | None = None
        question = ""
        with self._execution_session_context(
            record.session_id,
            employee_id,
        ) as session_record:
            if (
                session_record is not None
                and session_record.mode != ModeName.AGENTIC
            ):
                raise ExecutionStateError("仅 Agentic 会话支持 Execution 持久化执行")
            try:
                with self._open_db(request_control) as db:
                    check_request_control(request_control)
                    user = self._load_user_context(db, employee_id, request_control)
                    if (
                        record.identity_fingerprint
                        and self._identity_fingerprint(user)
                        != record.identity_fingerprint
                    ):
                        record = self._update_execution_record(
                            record,
                            execution_status=ExecutionStatus.FAILED,
                            agent_status="error",
                            error_summary="identity_changed",
                            confirmation_prompt=None,
                        )
                        return ExecutionOutcome(record, None)
                    config = MODE_CONFIGS[ModeName.AGENTIC]
                    deps = self._deps(
                        db,
                        user,
                        config,
                        request_control,
                        event_sink,
                    )
                    compiled = build_agentic_graph(
                        checkpointer=self._checkpointer_saver
                    )
                    config_dict = {
                        "configurable": {"thread_id": record.thread_id}
                    }
                    check_request_control(request_control)
                    snapshot = compiled.get_state(config_dict)
                    check_request_control(request_control)
                    values = dict(snapshot.values or {})
                    if not values:
                        record = self._update_execution_record(
                            record,
                            execution_status=ExecutionStatus.FAILED,
                            agent_status="error",
                            error_summary="checkpoint_missing",
                            confirmation_prompt=None,
                        )
                        return ExecutionOutcome(record, None)
                    check_request_control(request_control)
                    if not self._validate_execution_state_evidence(
                        values,
                        db,
                        user,
                        request_control=request_control,
                    ):
                        record = self._update_execution_record(
                            record,
                            execution_status=ExecutionStatus.FAILED,
                            agent_status="error",
                            error_summary="restored_evidence_invalid",
                            confirmation_prompt=None,
                        )
                        return ExecutionOutcome(record, None)
                    check_request_control(request_control)
                    question = str(values.get("question") or "")
                    record = self._update_execution_record(
                        record,
                        execution_status=ExecutionStatus.RUNNING,
                        error_summary=None,
                    )
                    if snapshot.next:
                        try:
                            check_request_control(request_control)
                            if use_resume_command:
                                final = compiled.invoke(
                                    Command(resume=resume_value),
                                    config=config_dict,
                                    context=AgenticRuntimeContext(
                                        deps=deps,
                                        node_hook=self._execution_node_hook,
                                    ),
                                )
                            else:
                                final = compiled.invoke(
                                    None,
                                    config=config_dict,
                                    context=AgenticRuntimeContext(
                                        deps=deps,
                                        node_hook=self._execution_node_hook,
                                    ),
                                )
                            check_request_control(request_control)
                        except RequestControlError:
                            raise
                        except Exception as error:  # noqa: BLE001 - 节点异常需保留 Checkpoint 并标记失败
                            record = self._update_execution_record(
                                record,
                                execution_status=ExecutionStatus.FAILED,
                                agent_status=None,
                                error_summary=(
                                    f"node_error:{type(error).__name__}"
                                ),
                                confirmation_prompt=None,
                            )
                            return ExecutionOutcome(record, None)
                        if final.get("__interrupt__"):
                            record = self._update_execution_record(
                                record,
                                execution_status=(
                                    ExecutionStatus.WAITING_CONFIRMATION
                                ),
                                confirmation_prompt=self._confirmation_prompt(
                                    final
                                ),
                                error_summary=None,
                            )
                            return ExecutionOutcome(record, None)
                    else:
                        final = values
                    check_request_control(request_control)
                    result = build_agentic_result(final, question, deps)
                    session_committed = record.session_committed
                    if session_record is not None:
                        check_request_control(request_control)
                        result, _ = session_record.chat_session.commit_result(
                            question,
                            result,
                            execution_id=record.execution_id,
                        )
                        session_committed = (
                            record.execution_id
                            in session_record.chat_session.committed_execution_ids
                        )
                    final_record = record
                    final_result = result
                    pending_updates = {
                        "execution_status": (
                            ExecutionStatus.CANCELLED
                            if result.status == AgentStatus.CANCELLED
                            else ExecutionStatus.COMPLETED
                        ),
                        "agent_status": result.status.value,
                        "confirmation_prompt": None,
                        "error_summary": None,
                        "session_committed": session_committed,
                    }
            except RequestControlError as error:
                return self._execution_abort_outcome(
                    record,
                    question=question,
                    error=error,
                    request_control=request_control,
                    owner_employee_id=employee_id,
                    session_id=record.session_id,
                    request_id=request_id,
                    event_sink=event_sink,
                )
            except (
                ApiAuthenticationError,
                InfrastructureError,
                ExecutionStateError,
            ):
                emit_error_terminal(event_sink, category="execution_resume_error")
                raise
            except Exception as error:
                logger.warning(
                    "api_execution_resume_failed execution_id=%s category=execution_resume_failed",
                    record.execution_id,
                )
                emit_error_terminal(event_sink, category="execution_resume_failed")
                raise InfrastructureError("execution_resume_failed") from error
        if (
            final_record is None
            or final_result is None
            or pending_updates is None
        ):
            emit_error_terminal(event_sink, category="execution_resume_failed")
            raise InfrastructureError("execution_resume_failed")
        final_record = self._update_execution_record(
            final_record,
            **pending_updates,
        )
        outcome = ExecutionOutcome(final_record, final_result)
        if event_sink is not None:
            response = build_execution_response(
                final_record,
                final_result,
                citation_store=self.citation_store,
                owner_employee_id=employee_id,
            )
            emit_event(
                event_sink,
                EventType.FINAL,
                final_payload_from_response(response),
            )
        return outcome

    def start_execution(
        self,
        question: str,
        employee_id: str,
        request_id: str,
        session_id: str | None = None,
        require_confirmation: bool = False,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
        emit_final: bool = True,
    ) -> ExecutionOutcome:
        emit_started(event_sink, mode="agentic", path="execution")
        if not self._execution_enabled():
            emit_error_terminal(event_sink, category="execution_persistence_unavailable")
            raise InfrastructureError("execution_persistence_unavailable")
        if request_control is not None:
            try:
                request_control.check()
            except RequestControlError as error:
                return self._execution_abort_outcome(
                    None,
                    question=question,
                    error=error,
                    request_control=request_control,
                    owner_employee_id=employee_id,
                    session_id=session_id,
                    request_id=request_id,
                    event_sink=event_sink,
                )
        final_record: ExecutionRecord | None = None
        final_result: AgentResult | None = None
        pending_updates: dict[str, Any] | None = None
        record: ExecutionRecord | None = None
        with self._execution_session_context(
            session_id,
            employee_id,
        ) as session_record:
            if (
                session_record is not None
                and session_record.mode != ModeName.AGENTIC
            ):
                raise ExecutionStateError("仅 Agentic 会话支持 Execution 持久化执行")
            try:
                with self._open_db(request_control) as db:
                    check_request_control(request_control)
                    if session_record is not None:
                        chat_session = session_record.chat_session
                        chat_session.deps = replace(
                            chat_session.deps,
                            db_client=db,
                            request_control=request_control,
                            event_sink=event_sink,
                        )
                        prepared = chat_session.prepare_turn(question)
                        if prepared.failure is not None:
                            user = chat_session.deps.user_context
                            record = self._new_execution_record(
                                owner_employee_id=employee_id,
                                session_id=session_id,
                                request_id=request_id,
                                identity_fingerprint=self._identity_fingerprint(
                                    user
                                ),
                            )
                            record = self._update_execution_record(
                                record,
                                execution_status=ExecutionStatus.FAILED,
                                agent_status=prepared.failure.status.value,
                                error_summary="session_prepare_failed",
                            )
                            return ExecutionOutcome(record, prepared.failure)
                        deps = prepared.deps
                        user = deps.user_context
                        history = prepared.history
                        prior_evidence = prepared.prior_business_evidence
                    else:
                        user = self._load_user_context(db, employee_id, request_control)
                        config = MODE_CONFIGS[ModeName.AGENTIC]
                        deps = self._deps(
                            db,
                            user,
                            config,
                            request_control,
                            event_sink,
                        )
                        history = None
                        prior_evidence = None
                    record = self._new_execution_record(
                        owner_employee_id=employee_id,
                        session_id=session_id,
                        request_id=request_id,
                        identity_fingerprint=self._identity_fingerprint(user),
                    )
                    initial_state = _initial_agentic_state(
                        question,
                        deps,
                        history=history,
                        prior_business_evidence=prior_evidence,
                        require_confirmation=require_confirmation,
                    )
                    compiled = build_agentic_graph(
                        checkpointer=self._checkpointer_saver
                    )
                    config_dict = {
                        "configurable": {"thread_id": record.thread_id}
                    }
                    try:
                        check_request_control(request_control)
                        final = compiled.invoke(
                            initial_state,
                            config=config_dict,
                            context=AgenticRuntimeContext(
                                deps=deps,
                                node_hook=self._execution_node_hook,
                            ),
                        )
                        check_request_control(request_control)
                    except RequestControlError:
                        raise
                    except Exception as error:  # noqa: BLE001 - 节点异常需保留 Checkpoint 并标记失败
                        record = self._update_execution_record(
                            record,
                            execution_status=ExecutionStatus.FAILED,
                            agent_status=None,
                            error_summary=f"node_error:{type(error).__name__}",
                            confirmation_prompt=None,
                        )
                        return ExecutionOutcome(record, None)
                    if final.get("__interrupt__"):
                        record = self._update_execution_record(
                            record,
                            execution_status=(
                                ExecutionStatus.WAITING_CONFIRMATION
                            ),
                            confirmation_prompt=self._confirmation_prompt(
                                final
                            ),
                            error_summary=None,
                        )
                        return ExecutionOutcome(record, None)
                    check_request_control(request_control)
                    result = build_agentic_result(final, question, deps)
                    session_committed = record.session_committed
                    if session_record is not None:
                        check_request_control(request_control)
                        result, _ = session_record.chat_session.commit_result(
                            question,
                            result,
                            execution_id=record.execution_id,
                        )
                        session_committed = (
                            record.execution_id
                            in session_record.chat_session.committed_execution_ids
                        )
                    final_record = record
                    final_result = result
                    pending_updates = {
                        "execution_status": (
                            ExecutionStatus.CANCELLED
                            if result.status == AgentStatus.CANCELLED
                            else ExecutionStatus.COMPLETED
                        ),
                        "agent_status": result.status.value,
                        "confirmation_prompt": None,
                        "error_summary": None,
                        "session_committed": session_committed,
                    }
            except RequestControlError as error:
                return self._execution_abort_outcome(
                    record,
                    question=question,
                    error=error,
                    request_control=request_control,
                    owner_employee_id=employee_id,
                    session_id=session_id,
                    request_id=request_id,
                    event_sink=event_sink,
                )
            except (
                ApiAuthenticationError,
                InfrastructureError,
                ExecutionStateError,
            ):
                emit_error_terminal(event_sink, category="execution_start_error")
                raise
            except Exception as error:
                logger.warning(
                    "api_execution_start_failed request_id=%s category=execution_start_failed",
                    request_id,
                )
                emit_error_terminal(event_sink, category="execution_start_failed")
                raise InfrastructureError("execution_start_failed") from error
        if (
            final_record is None
            or final_result is None
            or pending_updates is None
        ):
            emit_error_terminal(event_sink, category="execution_start_failed")
            raise InfrastructureError("execution_start_failed")
        final_record = self._update_execution_record(
            final_record,
            **pending_updates,
        )
        outcome = ExecutionOutcome(final_record, final_result)
        if emit_final and event_sink is not None:
            response = build_execution_response(
                final_record,
                final_result,
                citation_store=self.citation_store,
                owner_employee_id=employee_id,
            )
            emit_event(
                event_sink,
                EventType.FINAL,
                final_payload_from_response(response),
            )
        return outcome

    def resume_execution(
        self,
        execution_id: str,
        employee_id: str,
        request_id: str,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> ExecutionOutcome:
        with self._execution_lock(execution_id):
            record = self._load_execution_owned(execution_id, employee_id)
            if record.execution_status == ExecutionStatus.WAITING_CONFIRMATION:
                raise ExecutionStateError("执行正在等待人工确认，请使用 confirm 接口")
            if record.execution_status in {
                ExecutionStatus.COMPLETED,
                ExecutionStatus.CANCELLED,
            }:
                return self._completed_execution_outcome(record, employee_id)
            return self._continue_execution(
                record,
                employee_id,
                request_id,
                use_resume_command=False,
                resume_value=None,
                request_control=request_control,
                event_sink=event_sink,
            )

    def confirm_execution(
        self,
        execution_id: str,
        approved: bool,
        employee_id: str,
        request_id: str,
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> ExecutionOutcome:
        with self._execution_lock(execution_id):
            record = self._load_execution_owned(execution_id, employee_id)
            if record.execution_status != ExecutionStatus.WAITING_CONFIRMATION:
                raise ExecutionStateError("执行不在等待人工确认状态")
            return self._continue_execution(
                record,
                employee_id,
                request_id,
                use_resume_command=True,
                resume_value={"approved": bool(approved)},
                request_control=request_control,
                event_sink=event_sink,
            )

    def get_execution(
        self,
        execution_id: str,
        employee_id: str,
    ) -> ExecutionOutcome:
        with self._execution_lock(execution_id):
            record = self._load_execution_owned(execution_id, employee_id)
            if record.execution_status in {
                ExecutionStatus.COMPLETED,
                ExecutionStatus.CANCELLED,
            }:
                return self._completed_execution_outcome(record, employee_id)
            return ExecutionOutcome(record, None)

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
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> AgentResult:
        config = MODE_CONFIGS[ModeName(mode)]
        emit_started(event_sink, mode=config.name.value, path="chat")
        try:
            check_request_control(request_control)
            if self._execution_enabled() and config.name == ModeName.AGENTIC:
                outcome = self.start_execution(
                    question,
                    employee_id,
                    request_id,
                    session_id=None,
                    require_confirmation=False,
                    request_control=request_control,
                    event_sink=event_sink,
                    emit_final=False,
                )
                if outcome.result is None:
                    raise InfrastructureError("execution_failed")
                result = outcome.result
            else:
                with self._open_db(request_control) as db:
                    user = self._load_user_context(db, employee_id, request_control)
                    deps = self._deps(
                        db,
                        user,
                        config,
                        request_control,
                        event_sink,
                    )
                    result = self._run_with_rag_guard(
                        lambda: self._call_runner(question, deps, config)
                    )
            check_request_control(request_control)
            result = self._attach_init_stats(result)
        except RequestControlError as error:
            logger.info(
                "api_chat_controlled_abort request_id=%s mode=%s code=%s",
                request_id,
                config.name.value,
                error.code,
            )
            emit_control_terminal(event_sink, error)
            return self._control_abort_result(
                question,
                error,
                request_control=request_control,
                intent=AgentIntent.AGENTIC,
            )
        except (ApiAuthenticationError, InfrastructureError):
            emit_error_terminal(event_sink, category="authentication_or_infrastructure")
            raise
        except Exception as error:
            logger.warning(
                "api_execution_failed request_id=%s mode=%s category=execution_failed",
                request_id,
                config.name.value,
            )
            emit_error_terminal(event_sink, category="execution_failed")
            raise InfrastructureError("execution_failed") from error
        if event_sink is not None:
            response = build_chat_response(
                result,
                request_id=request_id,
                session_id=None,
                citation_store=self.citation_store,
                owner_employee_id=employee_id,
            )
            emit_event(
                event_sink,
                EventType.FINAL,
                final_payload_from_response(response),
            )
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
        request_control: RequestControl | None = None,
        event_sink: EventSink | None = None,
    ) -> tuple[AgentResult, SessionRecord]:
        record = self.session_manager.get_owned(session_id, employee_id)
        emit_started(event_sink, mode=record.mode.value, path="session")
        if request_control is not None:
            try:
                request_control.check()
            except RequestControlError as error:
                emit_control_terminal(event_sink, error)
                return (
                    self._control_abort_result(
                        question,
                        error,
                        request_control=request_control,
                    ),
                    record,
                )
        if self._execution_enabled() and record.mode == ModeName.AGENTIC:
            try:
                outcome = self.start_execution(
                    question,
                    employee_id,
                    request_id,
                    session_id=session_id,
                    require_confirmation=False,
                    request_control=request_control,
                    event_sink=event_sink,
                    emit_final=False,
                )
            except RequestControlError as error:
                emit_control_terminal(event_sink, error)
                return (
                    self._control_abort_result(
                        question,
                        error,
                        request_control=request_control,
                    ),
                    record,
                )
            if outcome.result is None:
                emit_error_terminal(event_sink, category="execution_failed")
                raise InfrastructureError("execution_failed")
            if event_sink is not None:
                response = build_chat_response(
                    outcome.result,
                    request_id=request_id,
                    session_id=session_id,
                    citation_store=self.citation_store,
                    owner_employee_id=employee_id,
                )
                emit_event(
                    event_sink,
                    EventType.FINAL,
                    final_payload_from_response(response),
                )
            return (
                outcome.result,
                self.session_manager.get_owned(session_id, employee_id),
            )
        with record.lock:
            record = self.session_manager.acquire_owned(session_id, employee_id)
            try:
                check_request_control(request_control)
                with self._open_db(request_control) as db:
                    record.chat_session.deps = replace(
                        record.chat_session.deps,
                        db_client=db,
                        request_control=request_control,
                        event_sink=event_sink,
                    )
                    result = self._run_with_rag_guard(
                        lambda: record.chat_session.ask(question)
                    )
                check_request_control(request_control)
                result = self._attach_init_stats(result)
            except RequestControlError as error:
                logger.info(
                    "api_session_message_controlled_abort request_id=%s session_id=%s code=%s",
                    request_id,
                    session_id,
                    error.code,
                )
                emit_control_terminal(event_sink, error)
                result = self._control_abort_result(
                    question,
                    error,
                    request_control=request_control,
                )
            except (ApiAuthenticationError, InfrastructureError):
                emit_error_terminal(event_sink, category="authentication_or_infrastructure")
                raise
            except Exception as error:
                logger.warning(
                    "api_session_message_failed request_id=%s session_id=%s "
                    "category=session_message_failed",
                    request_id,
                    session_id,
                )
                emit_error_terminal(event_sink, category="session_message_failed")
                raise InfrastructureError("session_message_failed") from error
            finally:
                try:
                    record.chat_session.deps = replace(
                        record.chat_session.deps,
                        request_control=None,
                        event_sink=None,
                    )
                except Exception as error:  # noqa: BLE001 - 清理请求级控制不影响锁释放
                    logger.debug(
                        "api_session_control_reset_failed category=%s",
                        type(error).__name__,
                    )
                self.session_manager.release_owned(session_id, employee_id)
        if event_sink is not None:
            response = build_chat_response(
                result,
                request_id=request_id,
                session_id=session_id,
                citation_store=self.citation_store,
                owner_employee_id=employee_id,
            )
            emit_event(
                event_sink,
                EventType.FINAL,
                final_payload_from_response(response),
            )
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
