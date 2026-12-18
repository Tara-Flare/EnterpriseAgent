"""候选评估样本构建与校验测试。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    build_evaluation_dataset,
    load_evaluation_dataset,
    load_evaluation_documents,
    section_answer,
    section_text,
)
from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.business import BusinessDataset, ExpenseCategory
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import CompanyConfig, Role, load_company_config
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    EvidenceItem,
    EvidenceSource,
    ExpectedTool,
    QuestionType,
    ReviewStatus,
    UserIdentity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
STRUCTURED_DIR = PROJECT_ROOT / "data" / "structured"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"


@pytest.fixture
def company() -> CompanyConfig:
    return load_company_config(CONFIG_PATH)


@pytest.fixture
def catalog():
    return load_document_catalog(CATALOG_PATH)


@pytest.fixture
def business() -> BusinessDataset:
    return load_business_data(STRUCTURED_DIR)


@pytest.fixture
def documents() -> dict[str, EnterpriseDocument]:
    return load_evaluation_documents(DOCUMENTS_DIR)


@pytest.fixture
def evaluation() -> EvaluationDataset:
    return load_evaluation_dataset(EVALUATION_PATH)


def test_build_evaluation_dataset(
    catalog,
    documents,
    business: BusinessDataset,
    company: CompanyConfig,
) -> None:
    dataset = build_evaluation_dataset(catalog, documents, business, company)
    type_counts = Counter(sample.question_type for sample in dataset.samples)
    split_counts = Counter(sample.split for sample in dataset.samples)

    assert len(dataset.samples) == 100
    assert type_counts == {
        QuestionType.SINGLE_DOCUMENT: 25,
        QuestionType.CROSS_DOCUMENT: 20,
        QuestionType.MULTI_HOP: 20,
        QuestionType.TOOL_CALL: 15,
        QuestionType.MULTI_TURN: 10,
        QuestionType.UNANSWERABLE: 5,
        QuestionType.PERMISSION: 5,
    }
    assert split_counts == {DatasetSplit.DEV: 30, DatasetSplit.TEST: 70}
    assert all(
        sample.review_status == ReviewStatus.PENDING for sample in dataset.samples
    )

    report = validate_evaluation_dataset(dataset, catalog, documents, business)

    assert report.ok
    assert report.counts["pending_review"] == 100


def test_groups_do_not_leak_across_splits(evaluation: EvaluationDataset) -> None:
    group_splits: dict[str, set[DatasetSplit]] = {}
    for sample in evaluation.samples:
        group_splits.setdefault(sample.group_id, set()).add(sample.split)

    assert all(len(splits) == 1 for splits in group_splits.values())


def test_permission_and_unanswerable_samples(evaluation: EvaluationDataset) -> None:
    permission = [
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.PERMISSION
    ]
    unanswerable = [
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.UNANSWERABLE
    ]

    assert len(permission) == 5
    assert len(unanswerable) == 5
    assert all(not sample.answerable for sample in permission + unanswerable)
    assert all(
        ExpectedTool.PERMISSION_CHECK in sample.expected_tools
        for sample in permission
    )
    assert all(not sample.evidence for sample in unanswerable)


def test_multi_turn_and_tool_samples(evaluation: EvaluationDataset) -> None:
    multi_turn = [
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.MULTI_TURN
    ]
    tool_call = [
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.TOOL_CALL
    ]

    assert all(len(sample.conversation) >= 2 for sample in multi_turn)
    assert all(sample.expected_tools for sample in tool_call)


def test_saved_evaluation_validates(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    report = validate_evaluation_dataset(evaluation, catalog, documents, business)

    assert report.ok
    assert report.counts == {
        "samples": 100,
        "dev": 30,
        "test": 70,
        "pending_review": 100,
    }


def test_missing_evidence_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    first = evaluation.samples[0]
    broken = first.model_copy(
        update={
            "evidence": [
                EvidenceItem(
                    source_type=EvidenceSource.DOCUMENT,
                    source_id="HR-999",
                    location="制度目的",
                    version="1.0",
                )
            ]
        }
    )
    tampered = evaluation.model_copy(
        update={"samples": [broken, *evaluation.samples[1:]]}
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "evidence.document_missing" for issue in report.issues)


def test_user_identity_mismatch_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    first = evaluation.samples[0]
    new_role = (
        Role.ADMIN if first.user_identity.role != Role.ADMIN else Role.EMPLOYEE
    )
    broken = first.model_copy(
        update={
            "user_identity": first.user_identity.model_copy(update={"role": new_role})
        }
    )
    tampered = evaluation.model_copy(
        update={"samples": [broken, *evaluation.samples[1:]]}
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "user.mismatch" for issue in report.issues)


def test_non_pending_sample_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    first = evaluation.samples[0].model_copy(
        update={"review_status": ReviewStatus.APPROVED}
    )
    tampered = evaluation.model_copy(
        update={"samples": [first, *evaluation.samples[1:]]}
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "review.not_pending" for issue in report.issues)


def test_multi_hop_expense_applicant_and_policy(
    evaluation: EvaluationDataset,
    business: BusinessDataset,
) -> None:
    expense_by_id = {expense.expense_id: expense for expense in business.expense_claims}
    employee_by_id = {employee.employee_id: employee for employee in business.employees}

    samples = [
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.MULTI_HOP and "报销" in sample.question
    ]
    assert samples
    for sample in samples:
        record = next(
            evidence
            for evidence in sample.evidence
            if evidence.location.startswith("expense_claims/")
        )
        expense = expense_by_id[record.source_id]
        applicant = employee_by_id[expense.employee_id]
        assert applicant.full_name in sample.reference_answer
        assert sample.user_identity.user_id == expense.employee_id
        doc_ids = {
            evidence.source_id
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.DOCUMENT
        }
        if expense.category == ExpenseCategory.TRAVEL:
            assert doc_ids == {"FIN-001"}
        else:
            assert doc_ids == {"FIN-002"}


def test_unauthorized_document_answerable_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    sample = next(
        sample
        for sample in evaluation.samples
        if sample.answerable
        and any(evidence.source_id == "FIN-004" for evidence in sample.evidence)
    )
    employee = next(
        employee
        for employee in business.employees
        if employee.department.value == "finance" and employee.role == Role.EMPLOYEE
    )
    broken = sample.model_copy(
        update={
            "user_identity": UserIdentity(
                user_id=employee.employee_id,
                role=employee.role,
                department=employee.department,
            )
        }
    )
    tampered = evaluation.model_copy(
        update={
            "samples": [
                broken if item.sample_id == sample.sample_id else item
                for item in evaluation.samples
            ]
        }
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "permission.document" for issue in report.issues)


def test_unauthorized_record_answerable_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    sample = next(
        sample
        for sample in evaluation.samples
        if sample.question_type == QuestionType.TOOL_CALL
        and any(
            evidence.location.startswith("expense_claims/")
            for evidence in sample.evidence
        )
    )
    expense_evidence = next(
        evidence
        for evidence in sample.evidence
        if evidence.location.startswith("expense_claims/")
    )
    expense = next(
        item for item in business.expense_claims if item.expense_id == expense_evidence.source_id
    )
    other_employee = next(
        employee
        for employee in business.employees
        if employee.department == expense.department
        and employee.employee_id != expense.employee_id
        and employee.role == Role.EMPLOYEE
    )
    broken = sample.model_copy(
        update={
            "user_identity": UserIdentity(
                user_id=other_employee.employee_id,
                role=other_employee.role,
                department=other_employee.department,
            )
        }
    )
    tampered = evaluation.model_copy(
        update={
            "samples": [
                broken if item.sample_id == sample.sample_id else item
                for item in evaluation.samples
            ]
        }
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "permission.record" for issue in report.issues)


def test_record_leak_between_splits_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    dev_sample = next(
        sample
        for sample in evaluation.samples
        if sample.split == DatasetSplit.DEV
        and any(evidence.source_type == EvidenceSource.STRUCTURED_RECORD for evidence in sample.evidence)
    )
    test_sample = next(
        sample
        for sample in evaluation.samples
        if sample.split == DatasetSplit.TEST
        and any(evidence.source_type == EvidenceSource.STRUCTURED_RECORD for evidence in sample.evidence)
    )
    shared = next(
        evidence
        for evidence in test_sample.evidence
        if evidence.source_type == EvidenceSource.STRUCTURED_RECORD
    )
    broken = dev_sample.model_copy(
        update={"evidence": [*dev_sample.evidence, shared]}
    )
    tampered = evaluation.model_copy(
        update={
            "samples": [
                broken if sample.sample_id == dev_sample.sample_id else sample
                for sample in evaluation.samples
            ]
        }
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "split.record_leak" for issue in report.issues)


def test_template_leak_between_splits_is_detected(
    catalog,
    documents,
    business: BusinessDataset,
    evaluation: EvaluationDataset,
) -> None:
    dev_sample = next(
        sample
        for sample in evaluation.samples
        if sample.split == DatasetSplit.DEV
        and sample.question_type == QuestionType.SINGLE_DOCUMENT
    )
    test_sample = next(
        sample
        for sample in evaluation.samples
        if sample.split == DatasetSplit.TEST
        and sample.question_type == QuestionType.SINGLE_DOCUMENT
    )
    broken = dev_sample.model_copy(update={"evidence": test_sample.evidence})
    tampered = evaluation.model_copy(
        update={
            "samples": [
                broken if sample.sample_id == dev_sample.sample_id else sample
                for sample in evaluation.samples
            ]
        }
    )

    report = validate_evaluation_dataset(tampered, catalog, documents, business)

    assert not report.ok
    assert any(issue.code == "split.template_leak" for issue in report.issues)


def test_questions_do_not_expose_document_metadata(
    evaluation: EvaluationDataset,
) -> None:
    doc_ids = {f"HR-{i:03d}" for i in range(1, 6)}
    doc_ids |= {f"FIN-{i:03d}" for i in range(1, 6)}
    doc_ids |= {f"ADM-{i:03d}" for i in range(1, 6)}
    doc_ids |= {f"IT-{i:03d}" for i in range(1, 6)}
    doc_ids |= {f"PROD-{i:03d}" for i in range(1, 6)}

    for sample in evaluation.samples:
        if sample.question_type not in {
            QuestionType.SINGLE_DOCUMENT,
            QuestionType.CROSS_DOCUMENT,
            QuestionType.MULTI_TURN,
        }:
            continue
        assert "《" not in sample.question
        assert "章节" not in sample.question
        assert not any(document_id in sample.question for document_id in doc_ids)


def test_section_answer_uses_full_section(
    documents: dict[str, EnterpriseDocument],
) -> None:
    document = documents["ADM-002"]
    full_text = section_text(document, "办公用品申领")
    answer = section_answer(document, "办公用品申领")

    assert len(full_text.splitlines()) > 1
    assert "申领范围" in answer
    assert "。" + "；" not in answer
