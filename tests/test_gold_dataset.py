"""Gold Dataset 冻结与 Gold 专用校验测试。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.gold_freeze import (
    EXPECTED_FINAL_SHA256,
    sha256_file,
)
from enterpriseagent.data_generation.gold_validation import validate_gold_dataset
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.evaluation import EvaluationSample, ReviewStatus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD = PROJECT_ROOT / "data" / "evaluation" / "gold_dataset.json"
DEV = PROJECT_ROOT / "data" / "evaluation" / "gold_dev.json"
TEST = PROJECT_ROOT / "data" / "evaluation" / "gold_test.json"
MANIFEST = PROJECT_ROOT / "data" / "evaluation" / "gold_manifest.json"
APPROVAL = PROJECT_ROOT / "data" / "evaluation" / "review" / "gold_approval_log.jsonl"
FINAL = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_final.json"


def load_split(path: Path) -> list[EvaluationSample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationSample.model_validate(item) for item in payload["samples"]]


@pytest.fixture(scope="module")
def context():
    catalog = load_document_catalog(PROJECT_ROOT / "configs" / "document_catalog.yaml")
    documents = load_evaluation_documents(PROJECT_ROOT / "data" / "documents")
    business = load_business_data(PROJECT_ROOT / "data" / "structured")
    gold = load_evaluation_dataset(GOLD)
    dev = load_split(DEV)
    test = load_split(TEST)
    return catalog, documents, business, gold, dev, test


def test_gold_structure_and_validation(context) -> None:
    catalog, documents, business, gold, dev, test = context
    assert len(gold.samples) == 100
    assert all(
        sample.review_status == ReviewStatus.APPROVED for sample in gold.samples
    )
    assert len(dev) == 30 and len(test) == 70
    assert Counter(sample.question_type.value for sample in gold.samples) == {
        "single_document": 25,
        "cross_document": 20,
        "multi_hop": 20,
        "tool_call": 15,
        "multi_turn": 10,
        "unanswerable": 5,
        "permission": 5,
    }
    report = validate_gold_dataset(
        gold, dev, test, catalog, documents, business
    )
    assert report.ok, [issue.message for issue in report.issues]
    assert report.counts == {
        "samples": 100,
        "dev": 30,
        "test": 70,
        "approved": 100,
    }


def test_gold_last_changes(context) -> None:
    _, _, _, gold, _, _ = context
    samples = {sample.sample_id: sample for sample in gold.samples}
    for sample_id in ("EV-0030", "EV-0060", "EV-0090", "EV-0099", "EV-0100"):
        assert samples[sample_id].required_evidence == []
    assert not any(
        item.source_id == "E0031"
        for item in samples["EV-0066"].required_evidence
    )
    ev0086 = samples["EV-0086"]
    assert "按本系统年假核算规则" in ev0086.reference_answer
    assert "病假记录不冲减年假余额" in ev0086.reference_answer
    assert not any(
        item in ev0086.answer_keypoints
        for item in ("病假不计入模拟数据的已用年假", "病假不占用年假额度")
    )
    assert "本系统仅将已批准年假计入已用额度，病假不冲减年假余额" in (
        ev0086.answer_keypoints
    )


def test_dev_exposure_and_no_record_leak(context) -> None:
    _, _, _, gold, dev, test = context
    for sample in gold.samples:
        if sample.development_exposure:
            assert sample.split.value == "dev"
    dev_records = {
        evidence.source_id
        for sample in dev
        for evidence in sample.evidence
        if evidence.source_type.value == "structured_record"
    }
    test_records = {
        evidence.source_id
        for sample in test
        for evidence in sample.evidence
        if evidence.source_type.value == "structured_record"
    }
    assert not (dev_records & test_records)


def test_manifest_and_hashes(context) -> None:
    _, _, _, gold, dev, test = context
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["evaluation_version"] == "phase_4.1.3-gold-v1"
    assert manifest["frozen_at"]
    assert manifest["final_candidate"]["sha256"] == EXPECTED_FINAL_SHA256
    assert sha256_file(FINAL) == EXPECTED_FINAL_SHA256
    assert manifest["counts"] == {
        "samples": 100,
        "dev": 30,
        "test": 70,
        "approved": 100,
    }
    assert manifest["development_exposure_count"] == 8
    assert manifest["template_reuse_class_count"] == 4
    assert len(manifest["documentation_hashes"]) == 25
    assert len(manifest["structured_data_hashes"]) >= 5
    assert manifest["core_git_commit"]
    assert "Test 结果不得" in " ".join(manifest["known_limitations"])
    for name, expected_path in (
        ("gold_dataset", GOLD),
        ("gold_dev", DEV),
        ("gold_test", TEST),
    ):
        assert manifest["gold_files"][name]["sha256"] == sha256_file(expected_path)
    assert (
        manifest["gold_files"]["gold_approval_log"]["sha256"]
        == sha256_file(APPROVAL)
    )
    assert len(gold.samples) == 100 and len(dev) == 30 and len(test) == 70


def test_approval_log_is_pending_free(context) -> None:
    rows = [
        json.loads(line)
        for line in APPROVAL.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 101
    assert rows[0]["event"] == "gold_freeze_approval"
    assert rows[0]["status"] == "approved"
    assert rows[0]["approval_source"] == "explicit user instruction"
    sample_rows = rows[1:]
    assert len(sample_rows) == 100
    assert {row["sample_id"] for row in sample_rows} == {
        sample.sample_id for sample in context[3].samples
    }
    assert all(row["status"] == "approved" for row in sample_rows)


def test_gold_validator_rejects_pending_review(context) -> None:
    catalog, documents, business, gold, dev, test = context
    pending = gold.model_copy(
        update={
            "samples": [
                gold.samples[0].model_copy(
                    update={"review_status": ReviewStatus.PENDING}
                ),
                *gold.samples[1:],
            ]
        }
    )
    report = validate_gold_dataset(
        pending, dev, test, catalog, documents, business
    )
    assert not report.ok
    assert any(issue.code == "gold.review_status" for issue in report.issues)
