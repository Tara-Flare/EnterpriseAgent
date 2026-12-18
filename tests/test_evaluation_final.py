"""最终候选集：ChatGPT V3 基线与定向补丁测试。"""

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
from enterpriseagent.data_generation.evaluation_final import (
    FINAL_PATCH_REASONS,
    build_final_v3,
    sha256_file,
    write_final_outputs,
)
from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    ExpectedTool,
    QuestionType,
    ReviewStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1 = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
V2 = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v2.json"
CODEX = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v3.json"
CHATGPT = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v3_chatgpt.json"


@pytest.fixture(scope="module")
def context():
    catalog = load_document_catalog(PROJECT_ROOT / "configs" / "document_catalog.yaml")
    documents = load_evaluation_documents(PROJECT_ROOT / "data" / "documents")
    business = load_business_data(PROJECT_ROOT / "data" / "structured")
    chatgpt = load_evaluation_dataset(CHATGPT)
    codex = load_evaluation_dataset(CODEX)
    result = build_final_v3(chatgpt, codex, documents, catalog, business)
    return catalog, documents, business, chatgpt, codex, result


def sample_map(dataset: EvaluationDataset) -> dict[str, object]:
    return {sample.sample_id: sample for sample in dataset.samples}


def test_final_structure_and_validation(context) -> None:
    catalog, documents, business, _chatgpt, _codex, result = context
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
    validation = validate_evaluation_dataset(
        dataset, catalog, documents, business
    )
    assert validation.ok
    assert result.audit_summary["record_overlap"] == []
    assert result.audit_summary["validation_issue_count"] == 0


def test_chatgpt_is_content_base(context) -> None:
    *_, chatgpt, _codex, result = context
    base = sample_map(chatgpt)
    final = sample_map(result.dataset)
    # EV-0001 is not in the targeted patch list.
    assert final["EV-0001"].question == base["EV-0001"].question
    assert final["EV-0001"].reference_answer == base["EV-0001"].reference_answer
    assert final["EV-0001"].evidence == base["EV-0001"].evidence
    # Split/group adjustments from ChatGPT are retained.
    for sample_id in ("EV-0016", "EV-0018", "EV-0020", "EV-0050"):
        assert final[sample_id].split == base[sample_id].split
        assert final[sample_id].group_id == base[sample_id].group_id
        assert final[sample_id].development_exposure == base[
            sample_id
        ].development_exposure


def test_targeted_patches(context) -> None:
    *_, result = context
    samples = sample_map(result.dataset)
    ev0004 = samples["EV-0004"]
    assert "试用期内依法享有相应休假权利" in ev0004.reference_answer
    for sample_id in ("EV-0006", "EV-0007", "EV-0016"):
        calls = samples[sample_id].required_tool_calls
        assert all(
            "limit" not in call.arguments
            for call in calls
            if call.tool_name == "get_leave_records"
        )
    ev0020 = samples["EV-0020"]
    assert ev0020.answerable is True
    assert ev0020.expected_statuses == ["not_found"]
    assert "answerable=true" in ev0020.review_notes
    assert "not_found" in ev0020.review_notes
    for sample_id in ("EV-0030", "EV-0060"):
        sample = samples[sample_id]
        assert sample.required_evidence
        assert all(
            item.location == "allowed_roles" for item in sample.required_evidence
        )
    for sample_id in ("EV-0090", "EV-0099", "EV-0100"):
        assert [
            item.source_id for item in samples[sample_id].required_evidence
        ] == ["IT-001"]
    ev0066 = samples["EV-0066"]
    profiles = [
        call for call in ev0066.required_tool_calls if call.tool_name == "get_employee_profile"
    ]
    assert len(profiles) == 1 and profiles[0].arguments.get("employee_id") == "E0034"
    ev0086 = samples["EV-0086"]
    assert any(
        item.source_id == "HR-003" and item.location == "请假类型与流程"
        for item in ev0086.evidence
    )
    assert ExpectedTool.DOCUMENT_SEARCH in ev0086.expected_tools


def test_no_fixed_limit_or_duplicate_tool_calls(context) -> None:
    *_, result = context
    for sample in result.dataset.samples:
        calls = [
            (
                call.tool_name,
                json.dumps(call.arguments, sort_keys=True),
            )
            for call in sample.required_tool_calls
        ]
        assert len(calls) == len(set(calls))
        assert all(
            call.arguments.get("limit") != 50
            for call in sample.required_tool_calls
        )
        if sample.question_type == QuestionType.MULTI_TURN:
            assert sample.conversation[-1].content == sample.question
            assert sample.turn_expectations


def test_patch_logs_and_sha(context, tmp_path: Path) -> None:
    *_, result = context
    outputs = write_final_outputs(
        result,
        v1_path=V1,
        v2_path=V2,
        codex_path=CODEX,
        chatgpt_path=CHATGPT,
        output_dir=tmp_path / "review",
    )
    assert outputs["final"].exists()
    assert len(
        outputs["revision_log"].read_text(encoding="utf-8").splitlines()
    ) == 100
    with outputs["review"].open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100
    assert all(row["human_review_status"] == "pending" for row in rows)
    hashes = json.loads(outputs["sha256"].read_text(encoding="utf-8"))
    assert set(hashes) == {
        "original_v1",
        "candidates_v2",
        "candidates_v3_codex",
        "candidates_v3_chatgpt",
        "candidates_final",
    }
    assert hashes["candidates_final"] == sha256_file(outputs["final"])
    assert hashes["original_v1"] == sha256_file(V1)
    assert hashes["candidates_v2"] == sha256_file(V2)
    assert hashes["candidates_v3_codex"] == sha256_file(CODEX)
    assert hashes["candidates_v3_chatgpt"] == sha256_file(CHATGPT)
    summary = json.loads(outputs["summary"].read_text(encoding="utf-8"))
    assert set(summary["patches"]) == set(FINAL_PATCH_REASONS)
    assert summary["validation_issue_count"] == 0
    EvaluationDataset.model_validate_json(outputs["final"].read_text(encoding="utf-8"))
