"""统一评估运行的数据模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SystemName(StrEnum):
    NAIVE_RAG = "naive_rag"
    ADVANCED_RAG = "advanced_rag"
    SINGLE_AGENT = "single_agent"
    AGENTIC_RAG = "agentic_rag"
    ADAPTIVE_AGENT = "adaptive_agent"


BASELINE_SYSTEMS: tuple[SystemName, ...] = (
    SystemName.NAIVE_RAG,
    SystemName.ADVANCED_RAG,
    SystemName.SINGLE_AGENT,
    SystemName.AGENTIC_RAG,
)


class CapabilitySupport(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class ExecutionStatus(StrEnum):
    COMPLETED = "completed"
    NOT_APPLICABLE = "not_applicable"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    SYSTEM_ERROR = "system_error"


class Scope(StrEnum):
    COMMON = "common"
    END_TO_END = "end_to_end"


class RunInput(BaseModel):
    """传给被测系统的唯一输入，不包含 Gold 评分字段。"""

    model_config = ConfigDict(extra="forbid")

    employee_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    user_messages: list[str] = Field(default_factory=list)


class TurnRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=1)
    user_message: str = Field(min_length=1)
    system_status: str | None = None
    answer: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    business_sources: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    wall_clock_ms: float = Field(default=0.0, ge=0.0)
    iterations: int | None = Field(default=None, ge=0)
    requested_tool_call_count: int | None = Field(default=None, ge=0)
    executed_tool_call_count: int | None = Field(default=None, ge=0)
    skipped_tool_call_count: int | None = Field(default=None, ge=0)
    duplicate_tool_call_count: int | None = Field(default=None, ge=0)
    retrieval_count: int | None = Field(default=None, ge=0)
    requested_retrieval_count: int | None = Field(default=None, ge=0)
    error: str | None = None
    raw_result: dict[str, Any] | None = None


class EvaluationRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    system_name: SystemName
    sample_id: str = Field(min_length=1)
    split: Literal["dev", "test"]
    scope: Scope
    question_type: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    capability_support: CapabilitySupport
    execution_status: ExecutionStatus
    system_status: str | None = None
    question: str = Field(min_length=1)
    answer: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    business_sources: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    tool_result: Any = None
    token_usage: dict[str, int] = Field(default_factory=dict)
    token_usage_available: dict[str, bool] = Field(default_factory=dict)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    wall_clock_ms: float = Field(default=0.0, ge=0.0)
    cold_start: bool = False
    iterations: int | None = Field(default=None, ge=0)
    requested_tool_call_count: int | None = Field(default=None, ge=0)
    executed_tool_call_count: int | None = Field(default=None, ge=0)
    skipped_tool_call_count: int | None = Field(default=None, ge=0)
    duplicate_tool_call_count: int | None = Field(default=None, ge=0)
    retrieval_count: int | None = Field(default=None, ge=0)
    requested_retrieval_count: int | None = Field(default=None, ge=0)
    error: str | None = None
    turns: list[TurnRunRecord] = Field(default_factory=list)
    raw_result: dict[str, Any] | None = None


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    total_tasks: int = Field(ge=0)
    completed: int = Field(ge=0)
    not_applicable: int = Field(ge=0)
    infrastructure_errors: int = Field(ge=0)
    system_errors: int = Field(ge=0)
    by_system: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_capability: dict[str, int] = Field(default_factory=dict)


class AdapterTurnResult(BaseModel):
    """Adapter 内部单轮结果。"""

    model_config = ConfigDict(extra="forbid")

    user_message: str = Field(min_length=1)
    system_status: str | None = None
    answer: str = ""
    raw_result: dict[str, Any] | None = None


class AdapterRunResult(BaseModel):
    """Adapter 对被测系统一次任务的统一结果。"""

    model_config = ConfigDict(extra="forbid")

    system_status: str | None = None
    answer: str = ""
    raw_result: dict[str, Any] | None = None
    turns: list[AdapterTurnResult] = Field(default_factory=list)
    error: str | None = None
