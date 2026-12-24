"""Gold Dataset V2 严格数据契约。

V2 契约独立于 V1 评估样本 Schema，不硬编码题目数量、Dev/Test 划分或
题型分布；这些约束由版本化 Profile / Manifest 提供。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enterpriseagent.schemas.company import DepartmentId, Role


class GoldV2StrictModel(BaseModel):
    """V2 基础模型：禁止未知字段。"""

    model_config = ConfigDict(extra="forbid")


class GoldV2QuestionType(StrEnum):
    SINGLE_DOCUMENT = "single_document"
    CROSS_DOCUMENT = "cross_document"
    MULTI_HOP = "multi_hop"
    TOOL_CALL = "tool_call"
    MULTI_TURN = "multi_turn"
    PERMISSION = "permission"
    UNANSWERABLE = "unanswerable"


class GoldV2Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GoldV2Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class GoldV2ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class GoldV2EvidenceSource(StrEnum):
    DOCUMENT = "document"
    STRUCTURED_RECORD = "structured_record"


class GoldV2KeypointKind(StrEnum):
    NUMERIC_FACT = "numeric_fact"
    ENTITY_FACT = "entity_fact"
    RULE = "rule"
    CALCULATION = "calculation"
    STATUS = "status"
    ABSENCE_BOUNDARY = "absence_boundary"
    SEMANTIC = "semantic"


class GoldV2ArgumentMode(StrEnum):
    EXACT = "exact"
    SELF_DEFAULT = "self_default"
    LIMIT_EXACT = "limit_exact"
    LIMIT_MAX = "limit_max"
    ANY = "any"
    MANUAL_REVIEW = "manual_review"


class GoldV2PermissionType(StrEnum):
    DOCUMENT_ACL = "document_acl"
    BUSINESS_RECORD_ACL = "business_record_acl"


class GoldV2DialogueRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class GoldV2UserIdentity(GoldV2StrictModel):
    user_id: str = Field(pattern=r"^E\d{4}$")
    role: Role
    department: DepartmentId | None = None


class GoldV2EvidenceItem(GoldV2StrictModel):
    evidence_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    source_type: GoldV2EvidenceSource
    source_id: str = Field(min_length=1)
    location: str = Field(min_length=1)
    version: str = Field(min_length=1)
    required: bool = True
    reason: str = ""
    support_scope: Literal["keypoint", "sample"] = "keypoint"
    necessity_note: str = ""


class GoldV2KeypointAnchors(GoldV2StrictModel):
    ids: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)
    units: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    statuses: list[str] = Field(default_factory=list)


class GoldV2Keypoint(GoldV2StrictModel):
    keypoint_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    text: str = Field(min_length=1)
    kind: GoldV2KeypointKind
    required: bool = True
    anchors: GoldV2KeypointAnchors = Field(default_factory=GoldV2KeypointAnchors)
    evidence_refs: list[str] = Field(default_factory=list)


class GoldV2ToolCall(GoldV2StrictModel):
    tool_call_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    argument_mode: GoldV2ArgumentMode = GoldV2ArgumentMode.EXACT
    required: bool = True


class GoldV2DisclosureRule(GoldV2StrictModel):
    rule_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    description: str = Field(min_length=1)
    forbidden_ids: list[str] = Field(default_factory=list)
    forbidden_fields: list[str] = Field(default_factory=list)
    prohibit_protected_values: bool = True
    allow_refusal_mention_id: bool = True


class GoldV2Permission(GoldV2StrictModel):
    permission_type: GoldV2PermissionType
    target_source_ids: list[str] = Field(default_factory=list)
    target_locations: list[str] = Field(default_factory=list)
    disclosure_rules: list[GoldV2DisclosureRule] = Field(default_factory=list)


class GoldV2DialogueTurn(GoldV2StrictModel):
    role: GoldV2DialogueRole
    content: str = Field(min_length=1)


class GoldV2TurnExpectation(GoldV2StrictModel):
    user_turn_index: int = Field(ge=1)
    expected_user: str = Field(min_length=1)
    expected_answer: str = ""
    keypoints: list[GoldV2Keypoint] = Field(default_factory=list)
    expected_statuses: list[str] = Field(default_factory=list)
    required_evidence: list[GoldV2EvidenceItem] = Field(default_factory=list)
    required_tool_calls: list[GoldV2ToolCall] = Field(default_factory=list)
    forbidden_disclosures: list[GoldV2DisclosureRule] = Field(default_factory=list)
    legacy_turn_index: int | None = Field(default=None, ge=1)


class GoldV2Provenance(GoldV2StrictModel):
    source_dataset: str = Field(min_length=1)
    source_sample_id: str = Field(min_length=1)
    source_file: str = ""
    source_sha256: str = ""
    migration_version: str = Field(min_length=1)
    auto_mapped_fields: list[str] = Field(default_factory=list)
    manual_review_fields: list[str] = Field(default_factory=list)


class GoldV2AuditInfo(GoldV2StrictModel):
    requires_manual_review: bool = False
    flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    review_disposition: Literal["revised", "retained", "disputed"] | None = None
    resolved_flags: list[str] = Field(default_factory=list)
    remaining_disputes: list[str] = Field(default_factory=list)


class GoldV2Sample(GoldV2StrictModel):
    sample_id: str = Field(pattern=r"^EV-\d{4}$")
    legacy_sample_id: str | None = None
    schema_version: Literal["gold-v2"] = "gold-v2"
    data_version: str = "2.0"
    group_id: str = Field(pattern=r"^G\d{2}$")
    group_name: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    question_type: GoldV2QuestionType
    difficulty: GoldV2Difficulty
    split: GoldV2Split
    user_identity: GoldV2UserIdentity
    expected_tools: list[str] = Field(default_factory=list)
    answerable: bool
    expected_statuses: list[str] = Field(default_factory=list)
    keypoints: list[GoldV2Keypoint] = Field(default_factory=list)
    required_evidence: list[GoldV2EvidenceItem] = Field(default_factory=list)
    reference_evidence: list[GoldV2EvidenceItem] = Field(default_factory=list)
    required_tool_calls: list[GoldV2ToolCall] = Field(default_factory=list)
    permission: GoldV2Permission | None = None
    conversation: list[GoldV2DialogueTurn] = Field(default_factory=list)
    user_turns: list[str] = Field(default_factory=list)
    turn_expectations: list[GoldV2TurnExpectation] = Field(default_factory=list)
    top_level_derived_from_final_turn: bool = False
    development_exposure: list[str] = Field(default_factory=list)
    expected_reasoning_steps: list[str] = Field(default_factory=list)
    review_notes: str = ""
    review_status: GoldV2ReviewStatus = GoldV2ReviewStatus.PENDING
    provenance: GoldV2Provenance
    audit: GoldV2AuditInfo = Field(default_factory=GoldV2AuditInfo)

    @field_validator("expected_tools")
    @classmethod
    def validate_unique_expected_tools(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("expected_tools 不能包含空值")
        if len(value) != len(set(value)):
            raise ValueError("expected_tools 不能重复")
        return value

    @field_validator("expected_statuses")
    @classmethod
    def validate_expected_statuses(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("expected_statuses 不能包含空值")
        return value


class GoldV2Dataset(GoldV2StrictModel):
    schema_version: Literal["gold-v2"] = "gold-v2"
    evaluation_version: str = Field(min_length=1)
    data_version: str = Field(default="2.0", min_length=1)
    samples: list[GoldV2Sample] = Field(min_length=1)


class GoldV2SplitDataset(GoldV2StrictModel):
    schema_version: Literal["gold-v2"] = "gold-v2"
    split: GoldV2Split
    samples: list[GoldV2Sample] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_split_membership(self) -> GoldV2SplitDataset:
        if any(sample.split != self.split for sample in self.samples):
            raise ValueError("拆分文件包含不属于该 split 的样本")
        return self


class GoldV2DatasetProfile(GoldV2StrictModel):
    """数据集规模与分布约束；由 Manifest 提供，不在 Schema 中硬编码。"""

    expected_samples: int | None = Field(default=None, ge=0)
    expected_dev: int | None = Field(default=None, ge=0)
    expected_test: int | None = Field(default=None, ge=0)
    question_type_counts: dict[str, int] = Field(default_factory=dict)
    difficulty_counts: dict[str, int] = Field(default_factory=dict)

    @field_validator("question_type_counts", "difficulty_counts")
    @classmethod
    def validate_counts(cls, value: dict[str, int]) -> dict[str, int]:
        if any(count < 0 for count in value.values()):
            raise ValueError("分布计数不能为负数")
        return value


class GoldV2FileHash(GoldV2StrictModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class GoldV2Manifest(GoldV2StrictModel):
    evaluation_version: str = Field(min_length=1)
    schema_version: Literal["gold-v2"] = "gold-v2"
    status: Literal["candidate_pending_review", "frozen"]
    frozen: bool
    frozen_at: str | None = None
    core_git_commit: str | None = None
    migration_version: str = Field(min_length=1)
    revision_version: str = ""
    source_v1: dict[str, Any] = Field(default_factory=dict)
    base_candidate: dict[str, GoldV2FileHash] = Field(default_factory=dict)
    gold_files: dict[str, GoldV2FileHash] = Field(default_factory=dict)
    review_files: dict[str, GoldV2FileHash] = Field(default_factory=dict)
    approval_log: GoldV2FileHash | None = None
    documentation_hashes: dict[str, str] = Field(default_factory=dict)
    structured_data_hashes: dict[str, str] = Field(default_factory=dict)
    company_config_sha256: str | None = None
    profile: GoldV2DatasetProfile = Field(default_factory=GoldV2DatasetProfile)
    counts: dict[str, int] = Field(default_factory=dict)
    question_type_counts: dict[str, int] = Field(default_factory=dict)
    difficulty_counts: dict[str, int] = Field(default_factory=dict)
    split_counts: dict[str, int] = Field(default_factory=dict)
    review_status_counts: dict[str, int] = Field(default_factory=dict)
    development_exposure: dict[str, list[str]] = Field(default_factory=dict)
    manual_review_count: int = Field(default=0, ge=0)
    known_limitations: list[str] = Field(default_factory=list)
    freeze_policy: str = ""
    scoring_contract: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_frozen_flag(self) -> GoldV2Manifest:
        if self.frozen != (self.status == "frozen"):
            raise ValueError("manifest 的 frozen 与 status 必须一致")
        if self.status == "frozen" and not self.frozen_at:
            raise ValueError("冻结 manifest 必须包含 frozen_at")
        return self
