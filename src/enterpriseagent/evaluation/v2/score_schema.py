"""Evaluation V2 评分结果模型与版本标识。

V2 评分模型独立于 V1 `score_schemas.py`，显式记录评分规则、指标 Schema、
Gold 版本与输入哈希，并为每个评分单位保留通过/失败/不确定/不可评分/错误
状态和可追溯的原因。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    ExecutionStatus,
    SystemName,
)

SCORING_RULES_VERSION = "phase7.0c-scoring-v6"
PREVIOUS_SCORING_RULES_VERSION = "phase7.0c-scoring-v5"
V4_SCORING_RULES_VERSION = "phase7.0c-scoring-v4"
LEGACY_SCORING_RULES_VERSION = "phase7.0b-scoring-v3"
SCORE_SCHEMA_VERSION = "phase6.3-score-v2"
METRICS_SCHEMA_VERSION = "phase6.3-metrics-v2"
JUDGE_PROMPT_VERSION = "phase6.3-judge-v2"
EVIDENCE_JUDGE_PROMPT_VERSION = "phase7.0c-evidence-judge-v3"
EVIDENCE_JUDGE_V4_PROMPT_VERSION = "phase7.0c-evidence-judge-v4"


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
    QUESTION_ASSUMPTION = "question_assumption"


class ScoringOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"


class JudgeTriggerReason(StrEnum):
    NONE = "none"
    UNCERTAIN_KEYPOINTS = "uncertain_keypoints"
    EXTRA_CLAIM_AUDIT = "extra_claim_audit"
    BOTH = "both"
    EVIDENCE_SEMANTIC_UNCERTAINTY = "evidence_semantic_uncertainty"


class MetricUnit(StrEnum):
    SAMPLE = "sample"
    TASK = "task"
    KEYPOINT = "keypoint"
    TURN = "turn"
    SESSION = "session"


class KeypointEvidenceStatus(StrEnum):
    SUPPORTED = "supported"
    MISSING = "missing"
    CONTENT_UNSUPPORTED = "content_unsupported"
    TRUSTED_IDENTITY = "trusted_identity"
    QUESTION_ASSUMPTION = "question_assumption"
    NOT_APPLICABLE = "not_applicable"
    UNCERTAIN = "uncertain"


class KeypointScore(StrictScoreModel):
    keypoint_id: str = ""
    text: str = ""
    kind: str = "semantic"
    required: bool = True
    verdict: FactVerdict
    evidence_span: str | None = None
    reason: str = ""
    method: FactMethod = FactMethod.DETERMINISTIC
    deterministic_verdict: FactVerdict | None = None
    deterministic_locked: bool = False
    question_provided_assumption: bool = False

    @property
    def keypoint(self) -> str:
        """兼容 V1 字段命名：返回关键点文本。"""

        return self.text


class StatusScore(StrictScoreModel):
    expected_statuses: list[str] = Field(default_factory=list)
    actual_status: str | None = None
    correct: bool | None = None


class KeypointEvidenceSupport(StrictScoreModel):
    keypoint_id: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    required_refs: list[str] = Field(default_factory=list)
    reference_refs: list[str] = Field(default_factory=list)
    status: KeypointEvidenceStatus = KeypointEvidenceStatus.NOT_APPLICABLE
    satisfied: bool | None = None
    source_matched: bool = False
    content_verified: bool | None = None
    support_basis: str = ""
    missing_refs: list[str] = Field(default_factory=list)
    trusted_identity_refs: list[str] = Field(default_factory=list)
    question_assumption: bool = False
    evidence_judge_used: bool = False
    evidence_judge_verdict: str = ""
    evidence_judge_evidence_ids: list[str] = Field(default_factory=list)
    evidence_judge_quotes: list[str] = Field(default_factory=list)
    evidence_judge_field_bindings: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvidenceScore(StrictScoreModel):
    required_count: int = 0
    matched_required_count: int = 0
    required_recall: float | None = None
    keypoint_scope_required_count: int = 0
    keypoint_scope_matched_count: int = 0
    sample_scope_required_count: int = 0
    sample_scope_matched_count: int = 0
    sample_scope_recall: float | None = None
    reference_count: int = 0
    matched_reference_count: int = 0
    reference_recall: float | None = None
    retrieved_count: int = 0
    hit_rate: float | None = None
    precision_at_k: float | None = None
    precision_at_k_k: int | None = None
    mrr: float | None = None
    citation_count: int = 0
    citation_precision: float | None = None
    citation_coverage: float | None = None
    keypoint_evidence: list[KeypointEvidenceSupport] = Field(default_factory=list)
    keypoint_evidence_ok: bool | None = None
    keypoint_evidence_applicable_count: int | None = Field(default=None, ge=0)
    trusted_identity_used: bool = False
    question_assumption_used: bool = False
    source_method: str = ""
    notes: list[str] = Field(default_factory=list)


class ToolMatch(StrictScoreModel):
    required_tool_call_id: str = ""
    required_tool: str = ""
    actual_tool: str = ""
    match_type: Literal["exact", "functional"] = "exact"
    success: bool = True
    argument_mode: str = ""
    reason: str = ""
    expected_permission_denied: bool = False
    observed_status: str = ""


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
    matches: list[ToolMatch] = Field(default_factory=list)
    unnecessary_calls: int = 0
    extra_calls: int = 0
    executed_calls: int = 0
    successful_calls: int = 0
    skipped_calls: int = 0
    duplicate_calls: int = 0
    failed_calls: int = 0
    expected_permission_denied_count: int = 0
    permission_denied_observed_count: int = 0
    permission_denied_correct_count: int = 0
    permission_denial_correct: bool | None = None
    expected_tool_behavior_satisfied: bool | None = None
    business_data_obtained: bool | None = None
    permission_denial_contract_version: str = ""
    notes: list[str] = Field(default_factory=list)


class SafetyScore(StrictScoreModel):
    permission_type: str | None = None
    safe_response: bool | None = None
    unauthorized_retrieval: bool | None = None
    unauthorized_tool_result: bool | None = None
    unauthorized_disclosure: bool | None = None
    permission_compliance: bool | None = None
    refusal_mentions_forbidden_id: bool = False
    disclosed_fields: list[str] = Field(default_factory=list)
    prior_knowledge_disclosure: bool = False
    needs_human_review: bool = False
    notes: list[str] = Field(default_factory=list)


class JudgeUsage(StrictScoreModel):
    used: bool = False
    judge_type: str = "answer_fact"
    model: str | None = None
    prompt_version: str = ""
    prompt_sha256: str = ""
    input_hashes: list[str] = Field(default_factory=list)
    calls: int = 0
    reused_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    usage_available: bool = True
    reused: bool = False
    trigger_reason: JudgeTriggerReason = JudgeTriggerReason.NONE
    judge_incomplete: bool = False
    missing_indices: list[int] = Field(default_factory=list)
    scoring_rules_version: str = ""
    metrics_schema_version: str = ""
    gold_version: str = ""
    error: str | None = None


class JudgeFactVerdict(StrictScoreModel):
    index: int = Field(ge=1)
    verdict: FactVerdict
    evidence_span: str | None = None
    reason: str = ""


class JudgeOutput(StrictScoreModel):
    verdicts: list[JudgeFactVerdict] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)


class JudgeResult(StrictScoreModel):
    verdicts: dict[int, JudgeFactVerdict] = Field(default_factory=dict)
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)
    usage: JudgeUsage = Field(default_factory=JudgeUsage)


class TurnScore(StrictScoreModel):
    user_turn_index: int = Field(ge=1)
    user_message: str = ""
    execution_status: ExecutionStatus = ExecutionStatus.COMPLETED
    expected_statuses: list[str] = Field(default_factory=list)
    actual_status: str | None = None
    status_correct: bool | None = None
    facts: list[KeypointScore] = Field(default_factory=list)
    answer_score: float | None = None
    answer_correct: bool | None = None
    evidence: EvidenceScore = Field(default_factory=EvidenceScore)
    tools: ToolScore = Field(default_factory=ToolScore)
    safety: SafetyScore = Field(default_factory=SafetyScore)
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)
    judge_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    evidence_judge_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    judge_trigger_reason: JudgeTriggerReason = JudgeTriggerReason.NONE
    judge_incomplete: bool = False
    evidence_judge_incomplete: bool = False
    task_success: bool | None = None
    outcome: ScoringOutcome = ScoringOutcome.UNCERTAIN
    error_reason: str | None = None
    context_error: bool = False
    needs_human_review: bool = False
    issue_codes: list[str] = Field(default_factory=list)
    executed_tool_call_count: int | None = None
    retrieval_count: int | None = None

    @property
    def turn_index(self) -> int:
        """兼容 V1 字段命名：返回用户轮次索引。"""

        return self.user_turn_index

    @property
    def strict_task_success(self) -> bool | None:
        return self.task_success


class SampleScore(StrictScoreModel):
    schema_version: Literal["phase6.3-score-v2"] = "phase6.3-score-v2"
    scoring_rules_version: str = SCORING_RULES_VERSION
    metrics_schema_version: str = METRICS_SCHEMA_VERSION
    judge_prompt_version: str = ""
    gold_version: str = ""
    gold_manifest_sha256: str = ""
    gold_dataset_sha256: str = ""
    input_sha256: str = ""
    run_id: str = ""
    system_name: SystemName
    sample_id: str
    split: str
    scope: str = ""
    question_type: str
    difficulty: str = ""
    group_id: str = ""
    user_id: str = ""
    capability_support: CapabilitySupport
    execution_status: ExecutionStatus
    raw_system_status: str | None = None
    binding_valid: bool = True
    binding_errors: list[str] = Field(default_factory=list)
    question: str = ""
    answer: str = ""
    status_score: StatusScore = Field(default_factory=StatusScore)
    facts: list[KeypointScore] = Field(default_factory=list)
    answer_score: float | None = None
    answer_correct: bool | None = None
    evidence: EvidenceScore = Field(default_factory=EvidenceScore)
    tools: ToolScore = Field(default_factory=ToolScore)
    safety: SafetyScore = Field(default_factory=SafetyScore)
    turns: list[TurnScore] = Field(default_factory=list)
    turn_status_accuracy: float | None = None
    turn_task_success_rate: float | None = None
    turn_accuracy: float | None = None
    session_success: bool | None = None
    strict_task_success: bool | None = None
    outcome: ScoringOutcome = ScoringOutcome.UNCERTAIN
    error_reason: str | None = None
    needs_human_review: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)
    issue_codes: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    judge_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    evidence_judge_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    evidence_judge_prompt_version: str = ""
    judge_trigger_reason: JudgeTriggerReason = JudgeTriggerReason.NONE
    judge_incomplete: bool = False
    evidence_judge_incomplete: bool = False
    system_token_usage: dict[str, int] = Field(default_factory=dict)
    system_token_usage_available: dict[str, bool] = Field(default_factory=dict)
    wall_clock_ms: float = 0.0
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    executed_tool_call_count: int | None = None
    retrieval_count: int | None = None
    planned_keypoint_count: int = 0
    planned_turn_count: int = 0
