"""候选评估集只读质量审查测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.evaluation_audit import (
    _answer_numeric_issues,
    audit_evaluation_dataset,
    sha256_file,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"


@pytest.fixture(scope="module")
def audit():
    company = load_company_config(PROJECT_ROOT / "configs" / "company.yaml")
    catalog = load_document_catalog(PROJECT_ROOT / "configs" / "document_catalog.yaml")
    business = load_business_data(PROJECT_ROOT / "data" / "structured")
    documents = load_evaluation_documents(PROJECT_ROOT / "data" / "documents")
    dataset = load_evaluation_dataset(EVALUATION_PATH)
    before = sha256_file(EVALUATION_PATH)
    report = audit_evaluation_dataset(
        dataset,
        catalog,
        documents,
        business,
        company,
        source_sha256=before,
        output_sha256=before,
    )
    return report


def sample_audit(report, sample_id: str):
    return next(item for item in report.samples if item.sample.sample_id == sample_id)


def issue_codes(report, sample_id: str) -> set[str]:
    return {issue.code for issue in sample_audit(report, sample_id).detected_issues}


def test_audit_covers_all_samples_without_modifying_source(audit) -> None:
    assert len(audit.samples) == 100
    assert audit.validation.ok
    assert audit.unchanged
    assert sha256_file(EVALUATION_PATH) == audit.source_sha256
    for item in audit.samples:
        assert item.sample.review_status.value == "pending"
        if item.sample.evidence:
            assert item.evidence_verification
        assert item.recommendation in {
            "ready_for_review",
            "revise",
            "replace",
            "manual_check",
        }


def test_topic_mapping_and_generic_section_are_detected(audit) -> None:
    assert {"topic_mismatch", "generic_section"}.issubset(issue_codes(audit, "EV-0001"))
    assert sample_audit(audit, "EV-0001").recommendation == "replace"


def test_cross_document_directness_issue_is_detected(audit) -> None:
    codes = issue_codes(audit, "EV-0004")
    assert "weak_topic_match" in codes
    assert "generic_section" in codes
    assert sample_audit(audit, "EV-0004").recommendation == "revise"


def test_multi_turn_context_dependency_issue_is_detected(audit) -> None:
    assert "multi_turn_dependency" in issue_codes(audit, "EV-0010")
    assert "multi_turn_dependency" in issue_codes(audit, "EV-0089")


def test_permission_acl_and_business_permission_are_distinguished(audit) -> None:
    assert "permission_acl_status_ambiguous" in issue_codes(audit, "EV-0030")
    assert "permission_acl_status_ambiguous" in issue_codes(audit, "EV-0060")
    assert "permission_question_leaks_record_value" in issue_codes(audit, "EV-0090")
    assert "permission_question_leaks_record_value" in issue_codes(audit, "EV-0099")
    assert "剩余" not in sample_audit(audit, "EV-0090").suggested_question


def test_data_leak_and_phase3_exposure_are_recorded(audit) -> None:
    assert audit.template_leaks
    assert audit.document_leaks
    assert "document_leak" in issue_codes(audit, "EV-0021")
    assert "phase3_exposure" in issue_codes(audit, "EV-0016")


def test_unsupported_numeric_fact_is_detected(audit) -> None:
    sample = next(
        item.sample for item in audit.samples if item.sample.sample_id == "EV-0018"
    )
    mutated = sample.model_copy(update={"reference_answer": "剩余 99999 天。"})
    issues = _answer_numeric_issues(mutated, "剩余 10 天。")

    assert [issue.code for issue in issues] == ["unsupported_numeric_fact"]


def test_known_good_tool_sample_can_be_ready(audit) -> None:
    assert sample_audit(audit, "EV-0009").recommendation == "ready_for_review"


def test_unanswerable_samples_are_marked_for_manual_confirmation(audit) -> None:
    for sample_id in ("EV-0050", "EV-0079", "EV-0080", "EV-0097", "EV-0098"):
        assert "unanswerable_manual_confirmation" in issue_codes(audit, sample_id)
        assert sample_audit(audit, sample_id).needs_human_review is True


def test_summary_counts_and_issue_taxonomy(audit) -> None:
    summary = audit.summary()
    assert summary["coverage"]["audited"] == 100
    assert summary["validation"]["ok"] is True
    assert sum(summary["review_recommendation_counts"].values()) == 100
    assert summary["issue_type_counts"]
    assert summary["capability_limits"]
