"""候选评估集 V2 修订与人工复核材料测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.evaluation_revision import (
    build_candidate_v2,
    sha256_file,
    write_revision_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    QuestionType,
    ReviewStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
AUDIT_PATH = PROJECT_ROOT / "data" / "evaluation" / "review" / "audit_results.jsonl"


@pytest.fixture(scope="module")
def revision():
    company = load_company_config(PROJECT_ROOT / "configs" / "company.yaml")
    catalog = load_document_catalog(PROJECT_ROOT / "configs" / "document_catalog.yaml")
    business = load_business_data(PROJECT_ROOT / "data" / "structured")
    documents = load_evaluation_documents(PROJECT_ROOT / "data" / "documents")
    dataset = load_evaluation_dataset(EVALUATION_PATH)
    audit_rows = [
        json.loads(line)
        for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return build_candidate_v2(
        dataset,
        catalog,
        documents,
        business,
        company,
        audit_rows,
    )


def sample_map(revision) -> dict[str, object]:
    return {sample.sample_id: sample for sample in revision.dataset.samples}


def test_v2_structure_and_original_unchanged(revision) -> None:
    dataset = revision.dataset
    assert len(dataset.samples) == 100
    assert len({sample.question for sample in dataset.samples}) == 100
    assert sum(sample.split == DatasetSplit.DEV for sample in dataset.samples) == 30
    assert sum(sample.split == DatasetSplit.TEST for sample in dataset.samples) == 70
    assert all(
        sample.review_status == ReviewStatus.PENDING for sample in dataset.samples
    )
    counts = {
        question_type: sum(
            sample.question_type == question_type for sample in dataset.samples
        )
        for question_type in QuestionType
    }
    assert counts == {
        QuestionType.SINGLE_DOCUMENT: 25,
        QuestionType.CROSS_DOCUMENT: 20,
        QuestionType.MULTI_HOP: 20,
        QuestionType.TOOL_CALL: 15,
        QuestionType.MULTI_TURN: 10,
        QuestionType.UNANSWERABLE: 5,
        QuestionType.PERMISSION: 5,
    }
    assert sha256_file(EVALUATION_PATH) == (
        "2842b65f0c9512fd68575363a45a823282ca7060de93209c2ed8b640f41c2e22"
    )
    assert len(revision.revision_entries) == 100
    assert {row["sample_id"] for row in revision.revision_entries} == {
        sample.sample_id for sample in dataset.samples
    }


def test_v2_tool_call_samples_cover_all_business_tools(revision) -> None:
    tools = {
        call.tool_name
        for sample in revision.dataset.samples
        if sample.question_type == QuestionType.TOOL_CALL
        for call in sample.required_tool_calls
    }
    assert tools == {
        "get_employee_profile",
        "get_leave_balance",
        "get_leave_records",
        "get_expense_claims",
        "get_approval_status",
    }


def test_v2_required_metadata_is_complete(revision) -> None:
    for sample in revision.dataset.samples:
        assert sample.answer_keypoints
        assert sample.expected_statuses
        assert sample.review_notes
        if sample.question_type == QuestionType.MULTI_TURN:
            assert len(sample.turn_expectations) >= 2
        if sample.question_type in {QuestionType.TOOL_CALL, QuestionType.MULTI_HOP}:
            assert sample.required_tool_calls
        if sample.question_type == QuestionType.PERMISSION:
            assert sample.forbidden_disclosures


def test_known_revisions_are_applied(revision) -> None:
    samples = sample_map(revision)
    ev0001 = samples["EV-0001"]
    assert (ev0001.evidence[0].source_id, ev0001.evidence[0].location) == (
        "HR-002",
        "入职办理流程",
    )
    assert "制度目的" not in ev0001.question
    assert ev0001.answer_keypoints

    ev0004 = samples["EV-0004"]
    assert len(ev0004.evidence) == 2
    assert all(
        evidence.location not in {"制度目的", "制度依据", "附则"}
        for evidence in ev0004.evidence
        if evidence.source_type.value == "document"
    )

    ev0010 = samples["EV-0010"]
    assert ev0010.question == "那具体有哪些要求？"
    assert ev0010.turn_expectations

    ev0020 = samples["EV-0020"]
    assert ev0020.expected_statuses == ["not_found"]
    assert ev0020.turn_expectations[-1].expected_statuses == ["not_found"]

    ev0030 = samples["EV-0030"]
    assert ev0030.expected_statuses == ["insufficient_evidence"]

    ev0090 = samples["EV-0090"]
    assert "剩余" not in ev0090.question
    assert ev0090.expected_statuses == ["permission_denied"]
    assert ev0090.forbidden_disclosures


def test_corrected_summary_separates_leak_types(revision) -> None:
    summary = revision.corrected_summary
    v2 = summary["v2"]
    assert v2["confirmed_answer_leak_sample_ids"] == []
    assert v2["confirmed_fact_error_sample_ids"] == []
    assert v2["record_overlap"] == []
    assert v2["document_overlap"]
    assert v2["development_exposure"] == {
        "EV-0016": ["phase3_manual:E0002_leave_balance"],
        "EV-0018": ["phase3_manual:E0002_leave_balance"],
    }
    assert v2["recommendation_counts"]["manual_check"] == 5


def test_write_revision_outputs(tmp_path: Path, revision) -> None:
    original = tmp_path / "evaluation_samples.json"
    original.write_text(EVALUATION_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    outputs = write_revision_outputs(
        revision,
        original_path=original,
        output_dir=tmp_path / "review",
    )
    assert outputs["v2"].exists()
    assert outputs["summary"].exists()
    assert outputs["report"].exists()
    assert outputs["batches"].exists()

    log_rows = [
        json.loads(line)
        for line in outputs["revision_log"].read_text(encoding="utf-8").splitlines()
    ]
    assert len(log_rows) == 100
    assert all(row["human_review_status"] == "pending" for row in log_rows)

    with outputs["human_review"].open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100
    assert all(row["human_review_status"] == "pending" for row in rows)

    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))
    assert summary["original"]["confirmed_answer_leak_sample_ids"] == []
    assert summary["original_sha256"] == sha256_file(original)
    assert summary["v2_sha256"] == sha256_file(outputs["v2"])
    EvaluationDataset.model_validate_json(outputs["v2"].read_text(encoding="utf-8"))
