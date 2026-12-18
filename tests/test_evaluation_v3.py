"""V3 候选评估集修订与人工复核材料测试。"""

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
from enterpriseagent.data_generation.evaluation_v3 import (
    V3_KEEP_IDS,
    build_candidate_v3,
    sha256_file,
    write_v3_outputs,
)
from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    QuestionType,
    ReviewStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
V2_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v2.json"
AUDIT_PATH = PROJECT_ROOT / "data" / "evaluation" / "review" / "audit_results.jsonl"


@pytest.fixture(scope="module")
def context():
    catalog = load_document_catalog(PROJECT_ROOT / "configs" / "document_catalog.yaml")
    documents = load_evaluation_documents(PROJECT_ROOT / "data" / "documents")
    business = load_business_data(PROJECT_ROOT / "data" / "structured")
    v2 = load_evaluation_dataset(V2_PATH)
    audit_rows = [
        json.loads(line)
        for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = build_candidate_v3(v2, documents, catalog, business, audit_rows)
    return catalog, documents, business, v2, result


def sample_map(dataset: EvaluationDataset) -> dict[str, object]:
    return {sample.sample_id: sample for sample in dataset.samples}


def test_v3_structure_and_versions(context) -> None:
    catalog, documents, business, _v2, result = context
    dataset = result.dataset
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
    assert sha256_file(V1_PATH) == (
        "2842b65f0c9512fd68575363a45a823282ca7060de93209c2ed8b640f41c2e22"
    )
    assert sha256_file(V2_PATH) == (
        "2f3f502973f45a2017165ba791c4ea15de6e57dcb0a2bbd1eab03d3e39dba5e9"
    )
    validation = validate_evaluation_dataset(
        dataset, catalog, documents, business
    )
    assert validation.ok
    assert validation.counts["pending_review"] == 100


def test_independent_review_and_revision_logs(context) -> None:
    *_, result = context
    decisions = [row["decision"] for row in result.independent_review]
    assert decisions.count("keep") == 10
    assert decisions.count("revise") == 90
    assert {row["sample_id"] for row in result.independent_review} == {
        sample.sample_id for sample in result.dataset.samples
    }
    assert len(result.revision_log) == 100
    assert all(
        row["human_review_status"] == "pending" for row in result.revision_log
    )


def test_keep_samples_preserve_core_content(context) -> None:
    *_, v2, result = context
    v2_map = sample_map(v2)
    v3_map = sample_map(result.dataset)
    for sample_id in V3_KEEP_IDS:
        before = v2_map[sample_id]
        after = v3_map[sample_id]
        assert after.question == before.question
        assert after.reference_answer == before.reference_answer
        assert after.evidence == before.evidence


def test_specific_revision_directions(context) -> None:
    *_, result = context
    samples = sample_map(result.dataset)
    ev0001 = samples["EV-0001"]
    assert "第五步" in ev0001.reference_answer
    assert "试用期" in ev0001.reference_answer
    ev0002 = samples["EV-0002"]
    assert "试用期为 3 个月" in ev0002.reference_answer
    ev0011 = samples["EV-0011"]
    assert "60 分钟" in ev0011.reference_answer
    ev0033 = samples["EV-0033"]
    assert "10000" in ev0033.reference_answer and "达到或超过" in ev0033.reference_answer
    ev0053 = samples["EV-0053"]
    assert "半年" in ev0053.reference_answer
    ev0016 = samples["EV-0016"]
    assert ev0016.user_identity.user_id == "E0005"
    assert not ev0016.development_exposure
    ev0018 = samples["EV-0018"]
    assert ev0018.user_identity.user_id == "E0006"
    assert "E0006" in ev0018.question or "本人" in ev0018.question
    ev0050 = samples["EV-0050"]
    assert "免费晚餐" not in ev0050.question


def test_cross_multi_hop_and_permission_specifics(context) -> None:
    *_, result = context
    samples = sample_map(result.dataset)
    ev0004 = samples["EV-0004"]
    assert {item.source_id for item in ev0004.evidence} == {"HR-002", "HR-005"}
    ev0084 = samples["EV-0084"]
    assert {item.source_id for item in ev0084.evidence} == {"PROD-002", "PROD-003"}
    ev0045 = samples["EV-0045"]
    assert "800" in ev0045.reference_answer and "pending" in ev0045.reference_answer
    ev0056 = samples["EV-0056"]
    assert "16.09" in ev0056.reference_answer and "不是额外可领取" in ev0056.reference_answer
    ev0094 = samples["EV-0094"]
    assert "118.41" in ev0094.reference_answer and "2000" in ev0094.reference_answer
    ev0030 = samples["EV-0030"]
    assert ev0030.expected_statuses == ["insufficient_evidence"]
    ev0090 = samples["EV-0090"]
    assert ev0090.expected_statuses == ["permission_denied"]
    assert "剩余" not in ev0090.question
    ev0099 = samples["EV-0099"]
    assert ev0099.user_identity.role.value == "manager"
    assert all(
        item.source_type.value != "structured_record"
        for item in ev0099.required_evidence
    )
    ev0100 = samples["EV-0100"]
    assert ev0100.user_identity.role.value == "admin"
    assert ev0100.required_tool_calls[0].tool_name == "get_approval_status"


def test_tool_coverage_and_multi_turn_conversations(context) -> None:
    *_, result = context
    samples = result.dataset.samples
    tools = {
        call.tool_name
        for sample in samples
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
    for sample in samples:
        if sample.question_type == QuestionType.MULTI_TURN:
            assert sample.conversation
            assert sample.conversation[-1].content == sample.question
            assert sample.turn_expectations
            for turn in sample.turn_expectations:
                assert turn.expected_statuses


def test_write_v3_outputs(tmp_path: Path, context) -> None:
    *_, result = context
    outputs = write_v3_outputs(
        result,
        v1_path=V1_PATH,
        v2_path=V2_PATH,
        output_dir=tmp_path / "review",
    )
    assert outputs["v3"].exists()
    assert outputs["report"].exists()
    assert len(
        outputs["independent_review"].read_text(encoding="utf-8").splitlines()
    ) == 100
    assert len(outputs["revision_log"].read_text(encoding="utf-8").splitlines()) == 100
    with outputs["human_review"].open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100
    assert all(row["human_review_status"] == "pending" for row in rows)
    EvaluationDataset.model_validate_json(outputs["v3"].read_text(encoding="utf-8"))
