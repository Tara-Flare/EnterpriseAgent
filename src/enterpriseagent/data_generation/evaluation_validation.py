"""候选评估样本校验。"""

from __future__ import annotations

from dataclasses import dataclass, field

from enterpriseagent.data_generation.business_data import DATA_VERSION
from enterpriseagent.data_generation.evaluation import section_text
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    EvidenceSource,
    QuestionType,
    ReviewStatus,
)


@dataclass(frozen=True)
class EvaluationIssue:
    sample_id: str
    code: str
    message: str


@dataclass
class EvaluationValidationReport:
    counts: dict[str, int]
    issues: list[EvaluationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def validate_evaluation_dataset(
    dataset: EvaluationDataset,
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
) -> EvaluationValidationReport:
    """校验评估样本的计数、证据、身份、审核状态与分组隔离。"""

    issues: list[EvaluationIssue] = []
    employee_map = {employee.employee_id: employee for employee in business.employees}
    expense_map = {expense.expense_id: expense for expense in business.expense_claims}
    leave_record_map = {record.leave_id: record for record in business.leave_records}
    approval_map = {approval.approval_id: approval for approval in business.approvals}
    record_ids = {
        *[employee.employee_id for employee in business.employees],
        *[balance.employee_id for balance in business.leave_balances],
        *[record.leave_id for record in business.leave_records],
        *[expense.expense_id for expense in business.expense_claims],
        *[approval.approval_id for approval in business.approvals],
    }

    def record_owner(source_id: str, location: str) -> str | None:
        prefix = location.split("/", 1)[0]
        if prefix in {"employees", "leave_balances"}:
            return source_id
        if prefix == "leave_records":
            record = leave_record_map.get(source_id)
            return record.employee_id if record is not None else None
        if prefix == "expense_claims":
            expense = expense_map.get(source_id)
            return expense.employee_id if expense is not None else None
        if prefix == "approvals":
            approval = approval_map.get(source_id)
            if approval is None:
                return None
            expense = expense_map.get(approval.expense_id)
            return expense.employee_id if expense is not None else None
        return None

    def can_access_record(user_role: Role, user_id: str, user_department, owner_id: str) -> bool:
        owner = employee_map.get(owner_id)
        if owner is None:
            return False
        if owner_id == user_id:
            return True
        if user_role == Role.MANAGER:
            return owner.department == user_department
        return False

    for sample in dataset.samples:
        if sample.review_status != ReviewStatus.PENDING:
            issues.append(
                EvaluationIssue(sample.sample_id, "review.not_pending", "候选样本必须保持待审核状态")
            )
        user = employee_map.get(sample.user_identity.user_id)
        if user is None:
            issues.append(
                EvaluationIssue(sample.sample_id, "user.missing", "提问用户不存在")
            )
        elif (
            user.role != sample.user_identity.role
            or user.department != sample.user_identity.department
        ):
            issues.append(
                EvaluationIssue(sample.sample_id, "user.mismatch", "用户身份与员工主数据不一致")
            )

        if sample.question_type == QuestionType.UNANSWERABLE:
            if sample.evidence:
                issues.append(
                    EvaluationIssue(
                        sample.sample_id,
                        "unanswerable.evidence",
                        "无答案样本不应引用证据",
                    )
                )
        elif sample.question_type == QuestionType.PERMISSION:
            if sample.answerable:
                issues.append(
                    EvaluationIssue(
                        sample.sample_id,
                        "permission.answerable",
                        "权限测试必须标记为不可回答",
                    )
                )
        elif not sample.answerable:
            issues.append(
                EvaluationIssue(
                    sample.sample_id,
                    "sample.answerable",
                    "非无答案/权限样本必须标记为可回答",
                )
            )

        for evidence in sample.evidence:
            if evidence.source_type == EvidenceSource.DOCUMENT:
                entry = catalog.by_id.get(evidence.source_id)
                if (
                    sample.answerable
                    and entry is not None
                    and sample.user_identity.role not in entry.allowed_roles
                ):
                    issues.append(
                        EvaluationIssue(
                            sample.sample_id,
                            "permission.document",
                            f"可回答样本越权引用文档：{evidence.source_id}",
                        )
                    )
                document = documents.get(evidence.source_id)
                if evidence.source_id not in catalog.by_id or document is None:
                    issues.append(
                        EvaluationIssue(
                            sample.sample_id,
                            "evidence.document_missing",
                            f"证据文档不存在：{evidence.source_id}",
                        )
                    )
                    continue
                if evidence.version != document.metadata.version:
                    issues.append(
                        EvaluationIssue(
                            sample.sample_id,
                            "evidence.version",
                            f"证据版本与文档不一致：{evidence.source_id}",
                        )
                    )
                if evidence.location != "allowed_roles":
                    try:
                        section_text(document, evidence.location)
                    except ValueError:
                        issues.append(
                            EvaluationIssue(
                                sample.sample_id,
                                "evidence.section",
                                f"证据章节不存在：{evidence.source_id}/{evidence.location}",
                            )
                        )
            else:
                if evidence.source_id not in record_ids:
                    issues.append(
                        EvaluationIssue(
                            sample.sample_id,
                            "evidence.record_missing",
                            f"证据业务记录不存在：{evidence.source_id}",
                        )
                    )
                if evidence.version != DATA_VERSION:
                    issues.append(
                        EvaluationIssue(
                            sample.sample_id,
                            "evidence.data_version",
                            "业务记录证据版本与数据版本不一致",
                        )
                    )
                if sample.answerable:
                    owner_id = record_owner(evidence.source_id, evidence.location)
                    if owner_id is None or not can_access_record(
                        sample.user_identity.role,
                        sample.user_identity.user_id,
                        sample.user_identity.department,
                        owner_id,
                    ):
                        issues.append(
                            EvaluationIssue(
                                sample.sample_id,
                                "permission.record",
                                f"可回答样本越权引用业务记录：{evidence.source_id}",
                            )
                        )

    dev_groups = {
        sample.group_id for sample in dataset.samples if sample.split == DatasetSplit.DEV
    }
    test_groups = {
        sample.group_id for sample in dataset.samples if sample.split == DatasetSplit.TEST
    }
    if dev_groups & test_groups:
        issues.append(
            EvaluationIssue("dataset", "split.group_overlap", "开发集与测试集分组重叠")
        )

    dev_records: set[str] = set()
    test_records: set[str] = set()
    dev_signatures: set[tuple[object, ...]] = set()
    test_signatures: set[tuple[object, ...]] = set()
    for sample in dataset.samples:
        if sample.question_type == QuestionType.UNANSWERABLE:
            continue
        records = {
            evidence.source_id
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.STRUCTURED_RECORD
        }
        document_evidence = tuple(
            sorted(
                (evidence.source_id, evidence.location)
                for evidence in sample.evidence
                if evidence.source_type == EvidenceSource.DOCUMENT
            )
        )
        signature = (
            sample.question_type.value,
            document_evidence,
            tuple(sorted(records)),
        )
        if sample.split == DatasetSplit.DEV:
            dev_records |= records
            dev_signatures.add(signature)
        else:
            test_records |= records
            test_signatures.add(signature)

    shared_records = dev_records & test_records
    for record_id in sorted(shared_records):
        issues.append(
            EvaluationIssue(
                "dataset",
                "split.record_leak",
                f"业务记录同时出现在开发集和测试集：{record_id}",
            )
        )
    for signature in sorted(dev_signatures & test_signatures):
        issues.append(
            EvaluationIssue(
                "dataset",
                "split.template_leak",
                f"开发集与测试集存在近似样本模板：{signature}",
            )
        )

    return EvaluationValidationReport(
        counts={
            "samples": len(dataset.samples),
            "dev": sum(1 for sample in dataset.samples if sample.split == DatasetSplit.DEV),
            "test": sum(1 for sample in dataset.samples if sample.split == DatasetSplit.TEST),
            "pending_review": sum(
                1 for sample in dataset.samples if sample.review_status == ReviewStatus.PENDING
            ),
        },
        issues=issues,
    )
