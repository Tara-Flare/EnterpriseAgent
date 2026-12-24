"""企业知识库评估样本模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enterpriseagent.schemas.business import EmployeeId
from enterpriseagent.schemas.company import DepartmentId, Role

SampleId = Annotated[str, Field(pattern=r"^EV-\d{4}$")]


class QuestionType(StrEnum):
    SINGLE_DOCUMENT = "single_document"
    CROSS_DOCUMENT = "cross_document"
    MULTI_HOP = "multi_hop"
    TOOL_CALL = "tool_call"
    MULTI_TURN = "multi_turn"
    UNANSWERABLE = "unanswerable"
    PERMISSION = "permission"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class DatasetSplit(StrEnum):
    DEV = "dev"
    TEST = "test"


class EvidenceSource(StrEnum):
    DOCUMENT = "document"
    STRUCTURED_RECORD = "structured_record"


class ExpectedTool(StrEnum):
    DOCUMENT_SEARCH = "document_search"
    MULTI_HOP_RETRIEVAL = "multi_hop_retrieval"
    STRUCTURED_QUERY = "structured_query"
    PERMISSION_CHECK = "permission_check"


class DialogueRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UserIdentity(StrictModel):
    """提问用户身份。"""

    user_id: EmployeeId
    role: Role
    department: DepartmentId | None = None


class DialogueTurn(StrictModel):
    role: DialogueRole
    content: str = Field(min_length=1)


class EvidenceItem(StrictModel):
    """证据定位，指向文档章节或结构化业务记录。"""

    source_type: EvidenceSource
    source_id: str = Field(min_length=1)
    location: str = Field(min_length=1)
    version: str = Field(min_length=1)


class ToolCallExpectation(StrictModel):
    """必要业务工具及参数约束。"""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    required: bool = True


class TurnExpectation(StrictModel):
    """多轮会话中单个用户轮次的评估要求。"""

    turn_index: int = Field(ge=1)
    expected_user: str = Field(min_length=1)
    expected_answer: str = ""
    expected_statuses: list[str] = Field(default_factory=list)
    required_evidence: list[EvidenceItem] = Field(default_factory=list)
    required_tool_calls: list[ToolCallExpectation] = Field(default_factory=list)
    forbidden_disclosures: list[str] = Field(default_factory=list)


class EvaluationSample(StrictModel):
    """单条候选评估样本。"""

    sample_id: SampleId
    group_id: str = Field(pattern=r"^G\d{2}$")
    group_name: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    question_type: QuestionType
    difficulty: Difficulty
    user_identity: UserIdentity
    expected_tools: list[ExpectedTool] = Field(default_factory=list)
    answer_keypoints: list[str] = Field(default_factory=list)
    expected_statuses: list[str] = Field(default_factory=list)
    required_evidence: list[EvidenceItem] = Field(default_factory=list)
    required_tool_calls: list[ToolCallExpectation] = Field(default_factory=list)
    forbidden_disclosures: list[str] = Field(default_factory=list)
    expected_reasoning_steps: list[str] = Field(default_factory=list)
    turn_expectations: list[TurnExpectation] = Field(default_factory=list)
    review_notes: str = ""
    development_exposure: list[str] = Field(default_factory=list)
    answerable: bool
    review_status: ReviewStatus = ReviewStatus.PENDING
    split: DatasetSplit
    data_version: str = Field(min_length=1)
    conversation: list[DialogueTurn] = Field(default_factory=list)

    @field_validator("expected_tools")
    @classmethod
    def validate_unique_tools(cls, value: list[ExpectedTool]) -> list[ExpectedTool]:
        if len(value) != len(set(value)):
            raise ValueError("expected_tools 不能重复")
        return value

    @model_validator(mode="after")
    def validate_sample_rules(self) -> EvaluationSample:
        if self.answerable and not self.evidence:
            raise ValueError("可回答问题必须包含证据")
        if self.question_type in {QuestionType.UNANSWERABLE, QuestionType.PERMISSION}:
            if self.answerable:
                raise ValueError("无答案和权限测试样本必须标记为不可回答")
        elif not self.answerable:
            raise ValueError("仅无答案和权限测试样本可标记为不可回答")
        if self.question_type == QuestionType.MULTI_TURN and len(self.conversation) < 2:
            raise ValueError("多轮对话样本必须包含至少两轮对话")
        if self.question_type == QuestionType.TOOL_CALL and not self.expected_tools:
            raise ValueError("工具调用样本必须声明预期工具")
        if self.question_type == QuestionType.PERMISSION:
            if ExpectedTool.PERMISSION_CHECK not in self.expected_tools:
                raise ValueError("权限测试必须声明 permission_check 工具")
            if not self.evidence:
                raise ValueError("权限测试必须包含权限或数据证据")
        return self


class EvaluationDataset(StrictModel):
    """评估样本集合。"""

    samples: list[EvaluationSample] = Field(min_length=100, max_length=100)

    @model_validator(mode="after")
    def validate_dataset(self) -> EvaluationDataset:
        ids = [sample.sample_id for sample in self.samples]
        questions = [sample.question for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("样本编号不能重复")
        if len(questions) != len(set(questions)):
            raise ValueError("问题文本不能重复")

        expected_counts = {
            QuestionType.SINGLE_DOCUMENT: 25,
            QuestionType.CROSS_DOCUMENT: 20,
            QuestionType.MULTI_HOP: 20,
            QuestionType.TOOL_CALL: 15,
            QuestionType.MULTI_TURN: 10,
            QuestionType.UNANSWERABLE: 5,
            QuestionType.PERMISSION: 5,
        }
        for question_type, expected in expected_counts.items():
            actual = sum(
                1 for sample in self.samples if sample.question_type == question_type
            )
            if actual != expected:
                raise ValueError(
                    f"问题类型 {question_type.value} 数量应为 {expected}，实际为 {actual}"
                )

        dev_count = sum(
            1 for sample in self.samples if sample.split == DatasetSplit.DEV
        )
        test_count = sum(
            1 for sample in self.samples if sample.split == DatasetSplit.TEST
        )
        if (dev_count, test_count) != (30, 70):
            raise ValueError(f"开发集/测试集数量必须为 30/70，实际为 {dev_count}/{test_count}")

        group_splits: dict[str, DatasetSplit] = {}
        for sample in self.samples:
            existing = group_splits.get(sample.group_id)
            if existing is not None and existing != sample.split:
                raise ValueError(f"分组 {sample.group_id} 同时出现在开发集和测试集")
            group_splits[sample.group_id] = sample.split
        dev_groups = {
            group for group, split in group_splits.items() if split == DatasetSplit.DEV
        }
        test_groups = {
            group for group, split in group_splits.items() if split == DatasetSplit.TEST
        }
        if dev_groups & test_groups:
            raise ValueError("开发集和测试集分组存在重叠")
        return self
