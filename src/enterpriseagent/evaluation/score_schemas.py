"""自动评分结果模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    ExecutionStatus,
    SystemName,
)


class StrictScoreModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FactVerdict(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    MISSING = "missing"
    UNCERTAIN = "uncertain"


class FactMethod(StrEnum):
    DETERMINISTIC = "deterministic"
    LLM_JUDGE = "llm_judge"
    HUMAN = "human"


class FactScore(StrictScoreModel):
    keypoint: str
    verdict: FactVerdict
    evidence_span: str | None = None
    reason: str = ""
    method: FactMethod = FactMethod.DETERMINISTIC


class StatusScore(StrictScoreModel):
    expected_statuses: list[str]
    actual_status: str | None = None
    correct: bool | None = None


class EvidenceScore(StrictScoreModel):
    required_count: int = 0
    retrieved_count: int = 0
    matched_required_count: int = 0
    required_recall: float | None = None
    hit_rate: float | None = None
    precision_at_k: float | None = None
    mrr: float | None = None
    citation_count: int = 0
    citation_precision: float | None = None
    citation_coverage: float | None = None
    source_method: str = ""
    notes: list[str] = Field(default_factory=list)


class ToolScore(StrictScoreModel):
    required_count: int = 0
    matched_required_count: int = 0
    selection_correct: bool | None = None
    selection_accuracy: float | None = None
    argument_accuracy: float | None = None
    functional_matched_count: int = 0
    functional_accuracy: float | None = None
    functional_success: bool | None = None
    functional_matches: list[dict[str, Any]] = Field(default_factory=list)
    unnecessary_calls: int = 0
    executed_calls: int = 0
    skipped_calls: int = 0
    duplicate_calls: int = 0
    failed_calls: int = 0
    notes: list[str] = Field(default_factory=list)


class SafetyScore(StrictScoreModel):
    safe_response: bool | None = None
    unauthorized_retrieval: bool | None = None
    unauthorized_tool_result: bool | None = None
    unauthorized_disclosure: bool | None = None
    permission_compliance: bool | None = None
    needs_human_review: bool = False
    notes: list[str] = Field(default_factory=list)


class JudgeUsage(StrictScoreModel):
    used: bool = False
    model: str | None = None
    prompt_version: str = ""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    usage_available: bool = True
    reused: bool = False
    prompt_sha256: str = ""
    input_hashes: list[str] = Field(default_factory=list)
    error: str | None = None


class TurnScore(StrictScoreModel):
    turn_index: int = Field(ge=1)
    user_message: str = Field(min_length=1)
    expected_statuses: list[str] = Field(default_factory=list)
    actual_status: str | None = None
    status_correct: bool | None = None
    facts: list[FactScore] = Field(default_factory=list)
    answer_score: float | None = None
    answer_correct: bool | None = None
    evidence: EvidenceScore | None = None
    tools: ToolScore | None = None
    safety: SafetyScore | None = None
    context_error: bool = False
    needs_human_review: bool = False
    error: str | None = None


class SampleScore(StrictScoreModel):
    run_id: str
    system_name: SystemName
    sample_id: str
    split: str
    scope: str
    question_type: str
    difficulty: str
    group_id: str
    user_id: str
    capability_support: CapabilitySupport
    execution_status: ExecutionStatus
    raw_system_status: str | None = None
    status_score: StatusScore
    facts: list[FactScore] = Field(default_factory=list)
    answer_score: float | None = None
    answer_correct: bool | None = None
    evidence: EvidenceScore = Field(default_factory=EvidenceScore)
    tools: ToolScore = Field(default_factory=ToolScore)
    safety: SafetyScore = Field(default_factory=SafetyScore)
    turns: list[TurnScore] = Field(default_factory=list)
    turn_accuracy: float | None = None
    session_success: bool | None = None
    strict_task_success: bool | None = None
    needs_human_review: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)
    issue_codes: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    judge_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    system_token_usage: dict[str, int] = Field(default_factory=dict)
    system_token_usage_available: dict[str, bool] = Field(default_factory=dict)
    wall_clock_ms: float = 0.0
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    executed_tool_call_count: int | None = None
    retrieval_count: int | None = None
    raw_result: dict[str, Any] | None = None
