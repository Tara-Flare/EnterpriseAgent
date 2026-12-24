"""LangGraph 单轮 Agent 的路由与结果模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.rag.schemas import CitationRef, RAGResult
from enterpriseagent.schemas.business import (
    ApprovalStatus,
    ExpenseCategory,
    LeaveStatus,
)
from enterpriseagent.schemas.chunk import Chunk

EmployeeIdArg = Annotated[str, Field(pattern=r"^E\d{4}$")]
ExpenseIdArg = Annotated[str, Field(pattern=r"^EXP-\d{4}$")]


class AgentIntent(StrEnum):
    KNOWLEDGE = "knowledge"
    BUSINESS = "business"
    CLARIFICATION = "clarification"
    DIRECT = "direct"
    UNSUPPORTED = "unsupported"
    AGENTIC = "agentic"


class AgentStatus(StrEnum):
    SUCCESS = "success"
    CLARIFICATION_REQUIRED = "clarification_required"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PERMISSION_DENIED = "permission_denied"
    NOT_FOUND = "not_found"
    UNSUPPORTED = "unsupported"
    PARTIAL_EVIDENCE = "partial_evidence"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    ERROR = "error"


class ToolName(StrEnum):
    SEARCH_KNOWLEDGE = "search_knowledge"
    GET_EMPLOYEE_PROFILE = "get_employee_profile"
    GET_LEAVE_BALANCE = "get_leave_balance"
    GET_LEAVE_RECORDS = "get_leave_records"
    GET_EXPENSE_CLAIMS = "get_expense_claims"
    GET_APPROVAL_STATUS = "get_approval_status"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FallbackDecision(StrictModel):
    """未发生原生工具调用时的非工具意图分类。"""

    intent: Literal["direct", "clarification", "unsupported"]
    message: str = Field(min_length=1)


class SearchKnowledgeArgs(StrictModel):
    query: str | None = Field(default=None, min_length=1)


class EmployeeProfileArgs(StrictModel):
    employee_id: EmployeeIdArg | None = None


class LeaveBalanceArgs(StrictModel):
    employee_id: EmployeeIdArg | None = None
    year: int | None = Field(default=None, ge=2000, le=2100)


class LeaveRecordsArgs(StrictModel):
    employee_id: EmployeeIdArg | None = None
    status: LeaveStatus | None = None
    limit: int = Field(default=20, ge=1, le=50)


class ExpenseClaimsArgs(StrictModel):
    employee_id: EmployeeIdArg | None = None
    status: ApprovalStatus | None = None
    category: ExpenseCategory | None = None
    limit: int = Field(default=20, ge=1, le=50)


class ApprovalStatusArgs(StrictModel):
    expense_id: ExpenseIdArg


class BusinessEvidenceRef(StrictModel):
    """经过校验的业务证据来源。"""

    label: str = Field(pattern=r"^B[1-9]\d*$")
    tool_name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list)
    status: str = Field(min_length=1)


class AgentResult(StrictModel):
    status: AgentStatus
    question: str = Field(min_length=1)
    intent: AgentIntent
    tool_name: ToolName | None = None
    answer: str = ""
    citations: list[CitationRef] = Field(default_factory=list)
    tool_result: Any = None
    rag_result: RAGResult | None = None
    routing_mode: Literal[
        "native_function_calling",
        "structured_fallback",
        "none",
        "adaptive_router",
    ] = "none"
    initial_route: str | None = None
    final_path: str | None = None
    route_reason: str | None = None
    route_upgrade_reason: str | None = None
    route_error: str | None = None
    router_calls: int = Field(default=0, ge=0)
    router_latency_ms: float = Field(default=0.0, ge=0.0)
    termination_reason: str | None = None
    evidence_gain: dict[str, Any] = Field(default_factory=dict)
    repeated_retrieval_count: int = Field(default=0, ge=0)
    no_progress_count: int = Field(default=0, ge=0)
    early_termination_triggered: bool = False
    verification_status: str | None = None
    verifier_calls: int = Field(default=0, ge=0)
    verifier_latency_ms: float = Field(default=0.0, ge=0.0)
    verifier_token_usage: dict[str, int] = Field(default_factory=dict)
    verifier_token_usage_available: dict[str, bool] = Field(default_factory=dict)
    contradiction_count: int = Field(default=0, ge=0)
    unsupported_claim_count: int = Field(default=0, ge=0)
    repair_attempted: bool = False
    repair_success: bool = False
    verification_error: str | None = None
    planning_optimization_enabled: bool = False
    context_resolution_enabled: bool = False
    resolved_query: str | None = None
    inherited_conditions: dict[str, Any] = Field(default_factory=dict)
    updated_conditions: dict[str, Any] = Field(default_factory=dict)
    context_resolution_status: str | None = None
    context_conditions: dict[str, Any] = Field(default_factory=dict)
    tool_call_purposes: list[dict[str, Any]] = Field(default_factory=list)
    planning_termination_reason: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    session_token_usage: dict[str, int] = Field(default_factory=dict)
    session_token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)
    business_sources: list[BusinessEvidenceRef] = Field(default_factory=list)
    knowledge_chunks: list[Chunk] = Field(default_factory=list)
    business_evidence: list[dict[str, Any]] = Field(default_factory=list)
    evidence_stats: dict[str, int] = Field(default_factory=dict)
    iterations: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    requested_tool_call_count: int = Field(default=0, ge=0)
    executed_tool_call_count: int = Field(default=0, ge=0)
    skipped_tool_call_count: int = Field(default=0, ge=0)
    duplicate_tool_call_count: int = Field(default=0, ge=0)
    retrieval_count: int = Field(default=0, ge=0)
    requested_retrieval_count: int = Field(default=0, ge=0)
    cold_start: bool = False
    error: str | None = None
