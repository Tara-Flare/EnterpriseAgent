"""Gold Dataset 冻结校验。"""

from __future__ import annotations

from dataclasses import dataclass, field

from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    EvaluationSample,
    EvidenceSource,
    QuestionType,
    ReviewStatus,
)


@dataclass(frozen=True)
class GoldValidationIssue:
    code: str
    message: str


@dataclass
class GoldValidationReport:
    counts: dict[str, int]
    issues: list[GoldValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def _record_ids(samples: list[EvaluationSample]) -> set[str]:
    return {
        evidence.source_id
        for sample in samples
        for evidence in sample.evidence
        if evidence.source_type == EvidenceSource.STRUCTURED_RECORD
    }


def validate_gold_dataset(
    gold: EvaluationDataset,
    dev: list[EvaluationSample],
    test: list[EvaluationSample],
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
) -> GoldValidationReport:
    issues: list[GoldValidationIssue] = []
    samples = gold.samples

    if len(samples) != 100:
        issues.append(GoldValidationIssue("gold.count", "Gold 样本数必须为 100"))
    if any(sample.review_status != ReviewStatus.APPROVED for sample in samples):
        issues.append(
            GoldValidationIssue(
                "gold.review_status", "Gold 全部样本必须为 approved"
            )
        )

    type_counts = {
        question_type: sum(
            1 for sample in samples if sample.question_type == question_type
        )
        for question_type in QuestionType
    }
    expected_types = {
        QuestionType.SINGLE_DOCUMENT: 25,
        QuestionType.CROSS_DOCUMENT: 20,
        QuestionType.MULTI_HOP: 20,
        QuestionType.TOOL_CALL: 15,
        QuestionType.MULTI_TURN: 10,
        QuestionType.UNANSWERABLE: 5,
        QuestionType.PERMISSION: 5,
    }
    if type_counts != expected_types:
        issues.append(
            GoldValidationIssue(
                "gold.question_type_counts",
                f"题型分布不符合预期：{type_counts}",
            )
        )

    if len(dev) != 30 or len(test) != 70:
        issues.append(
            GoldValidationIssue(
                "gold.split_counts",
                f"Dev/Test 必须为 30/70，实际 {len(dev)}/{len(test)}",
            )
        )

    gold_by_id = {sample.sample_id: sample for sample in samples}
    dev_by_id = {sample.sample_id: sample for sample in dev}
    test_by_id = {sample.sample_id: sample for sample in test}
    if set(dev_by_id) | set(test_by_id) != set(gold_by_id):
        issues.append(
            GoldValidationIssue(
                "gold.split_ids", "拆分文件样本 ID 与完整 Gold 不一致"
            )
        )
    if set(dev_by_id) & set(test_by_id):
        issues.append(
            GoldValidationIssue(
                "gold.split_overlap", "Dev/Test 拆分文件存在重复样本"
            )
        )
    for sample_id, sample in gold_by_id.items():
        expected = dev_by_id.get(sample_id) or test_by_id.get(sample_id)
        if expected is None:
            continue
        if sample.model_dump(mode="json") != expected.model_dump(mode="json"):
            issues.append(
                GoldValidationIssue(
                    "gold.split_content",
                    f"拆分文件与完整 Gold 内容不一致：{sample_id}",
                )
            )
        expected_split = (
            DatasetSplit.DEV if sample_id in dev_by_id else DatasetSplit.TEST
        )
        if sample.split != expected_split:
            issues.append(
                GoldValidationIssue(
                    "gold.split_mismatch",
                    f"样本 {sample_id} 的 split 与拆分文件不一致",
                )
            )

    group_splits: dict[str, DatasetSplit] = {}
    for sample in samples:
        existing = group_splits.get(sample.group_id)
        if existing is not None and existing != sample.split:
            issues.append(
                GoldValidationIssue(
                    "gold.group_split",
                    f"分组 {sample.group_id} 同时出现在 Dev/Test",
                )
            )
        group_splits[sample.group_id] = sample.split

    dev_records = _record_ids(dev)
    test_records = _record_ids(test)
    shared_records = sorted(dev_records & test_records)
    if shared_records:
        issues.append(
            GoldValidationIssue(
                "gold.record_leak",
                "业务记录跨 Dev/Test：" + "、".join(shared_records),
            )
        )

    for sample in samples:
        if sample.development_exposure and sample.split != DatasetSplit.DEV:
            issues.append(
                GoldValidationIssue(
                    "gold.exposure_not_dev",
                    f"开发暴露样本必须在 Dev：{sample.sample_id}",
                )
            )

    for sample in samples:
        if sample.question_type != QuestionType.MULTI_TURN:
            continue
        if not sample.conversation or sample.conversation[-1].content != sample.question:
            issues.append(
                GoldValidationIssue(
                    "gold.multi_turn_conversation",
                    f"多轮最后一问与 conversation 不一致：{sample.sample_id}",
                )
            )
        user_turns = [
            turn.content
            for turn in sample.conversation
            if turn.role.value == "user"
        ]
        if sample.question not in user_turns:
            issues.append(
                GoldValidationIssue(
                    "gold.multi_turn_question",
                    f"多轮 question 不在 user 轮次中：{sample.sample_id}",
                )
            )
        for expectation in sample.turn_expectations:
            if expectation.expected_user not in user_turns:
                issues.append(
                    GoldValidationIssue(
                        "gold.turn_expectation",
                        f"轮次预期用户问题不在 conversation："
                        f"{sample.sample_id}/{expectation.turn_index}",
                    )
                )
            if not expectation.expected_statuses:
                issues.append(
                    GoldValidationIssue(
                        "gold.turn_status",
                        f"轮次缺少预期状态：{sample.sample_id}/{expectation.turn_index}",
                    )
                )

    for sample in samples:
        if sample.question_type != QuestionType.PERMISSION:
            continue
        if sample.required_evidence:
            issues.append(
                GoldValidationIssue(
                    "gold.permission_required_evidence",
                    f"权限题 required_evidence 必须为空：{sample.sample_id}",
                )
            )
        if any(
            item.source_type == EvidenceSource.STRUCTURED_RECORD
            for item in sample.required_evidence
        ):
            issues.append(
                GoldValidationIssue(
                    "gold.permission_target_evidence",
                    f"权限题不要求获取目标受限数据：{sample.sample_id}",
                )
            )

    # Reuse the candidate validator on a pending clone, without weakening the
    # original pending-only rule.
    pending_clone = EvaluationDataset(
        samples=[
            sample.model_copy(update={"review_status": ReviewStatus.PENDING})
            for sample in samples
        ]
    )
    candidate_report = validate_evaluation_dataset(
        pending_clone, catalog, documents, business
    )
    for issue in candidate_report.issues:
        if issue.code == "review.not_pending":
            continue
        issues.append(
            GoldValidationIssue(
                "gold.candidate_validation",
                f"{issue.sample_id}:{issue.code}:{issue.message}",
            )
        )

    return GoldValidationReport(
        counts={
            "samples": len(samples),
            "dev": len(dev),
            "test": len(test),
            "approved": sum(
                1 for sample in samples if sample.review_status == ReviewStatus.APPROVED
            ),
        },
        issues=issues,
    )
