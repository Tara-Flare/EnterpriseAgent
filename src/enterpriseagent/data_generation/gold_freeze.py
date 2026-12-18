"""Gold Dataset 最终冻结。"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.data_generation.evaluation import load_evaluation_dataset
from enterpriseagent.data_generation.evaluation_audit import _normalize_template
from enterpriseagent.data_generation.gold_validation import validate_gold_dataset
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    EvaluationDataset,
    EvaluationSample,
    EvidenceSource,
    ReviewStatus,
)

EXPECTED_FINAL_SHA256 = (
    "6e07f2c92dbb4590307b5b3c9db67a31e390256781f0031e59fe19783cef453c"
)
GOLD_VERSION = "phase_4.1.3-gold-v1"
PERMISSION_IDS = {"EV-0030", "EV-0060", "EV-0090", "EV-0099", "EV-0100"}
GOLD_CHANGE_REASONS = {
    "EV-0030": "权限题 required_evidence 清空，evidence 仅保留为审核依据。",
    "EV-0060": "权限题 required_evidence 清空，evidence 仅保留为审核依据。",
    "EV-0090": "权限题 required_evidence 清空，evidence 仅保留为审核依据。",
    "EV-0099": "权限题 required_evidence 清空，evidence 仅保留为审核依据。",
    "EV-0100": "权限题 required_evidence 清空，evidence 仅保留为审核依据。",
    "EV-0066": "本人身份由可信 user_identity 提供；required_evidence 不再要求本人 E0031 档案。",
    "EV-0086": "按本系统年假核算规则表述病假与年假余额关系，并同步 answer_keypoints。",
}


@dataclass
class GoldFreezeResult:
    gold: EvaluationDataset
    dev: list[EvaluationSample]
    test: list[EvaluationSample]
    manifest: dict[str, Any]
    approval_entries: list[dict[str, Any]]
    output_paths: dict[str, Path]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_commit(project_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _apply_gold_changes(sample: EvaluationSample) -> EvaluationSample:
    if sample.sample_id in PERMISSION_IDS:
        return sample.model_copy(update={"required_evidence": []})
    if sample.sample_id == "EV-0066":
        required = [
            item
            for item in sample.required_evidence
            if not (
                item.source_type == EvidenceSource.STRUCTURED_RECORD
                and item.source_id == "E0031"
                and item.location == "employees/E0031"
            )
        ]
        return sample.model_copy(update={"required_evidence": required})
    if sample.sample_id == "EV-0086":
        answer = sample.reference_answer.replace(
            "根据制度，病假不占用年假额度",
            "按本系统年假核算规则，仅已批准年假计入已用额度，病假记录不冲减年假余额",
        )
        keypoints = [
            item
            for item in sample.answer_keypoints
            if item
            not in {
                "病假不计入模拟数据的已用年假",
                "病假不占用年假额度",
            }
        ]
        new_keypoint = "本系统仅将已批准年假计入已用额度，病假不冲减年假余额"
        if new_keypoint not in keypoints:
            keypoints.append(new_keypoint)
        return sample.model_copy(
            update={"reference_answer": answer, "answer_keypoints": keypoints}
        )
    return sample


def _template_and_exposure_summary(
    gold: EvaluationDataset,
    business: BusinessDataset,
) -> tuple[int, dict[str, list[str]]]:
    group_names = {sample.group_name for sample in gold.samples}
    employee_names = {employee.full_name for employee in business.employees}
    dev: set[str] = set()
    test: set[str] = set()
    for sample in gold.samples:
        template = _normalize_template(sample.question, group_names, employee_names)
        if sample.split == DatasetSplit.DEV:
            dev.add(template)
        else:
            test.add(template)
    exposure = {
        sample.sample_id: sample.development_exposure
        for sample in gold.samples
        if sample.development_exposure
    }
    return len(dev & test), exposure


def freeze_gold_dataset(
    final_path: Path,
    *,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    business: BusinessDataset,
    project_root: Path,
) -> GoldFreezeResult:
    final_sha = sha256_file(final_path)
    if final_sha != EXPECTED_FINAL_SHA256:
        raise ValueError(
            f"Final 候选集 SHA256 不匹配：{final_sha} != {EXPECTED_FINAL_SHA256}"
        )
    dataset = load_evaluation_dataset(final_path)
    changed_samples = [
        _apply_gold_changes(sample).model_copy(
            update={"review_status": ReviewStatus.APPROVED}
        )
        for sample in dataset.samples
    ]
    gold = EvaluationDataset(samples=changed_samples)
    dev = [sample for sample in gold.samples if sample.split == DatasetSplit.DEV]
    test = [sample for sample in gold.samples if sample.split == DatasetSplit.TEST]
    report = validate_gold_dataset(
        gold, dev, test, catalog, documents, business
    )
    if not report.ok:
        raise ValueError("Gold 校验失败：" + "; ".join(issue.message for issue in report.issues))

    frozen_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    template_count, exposure = _template_and_exposure_summary(gold, business)
    process_artifacts = [
        "data/evaluation/review/audit_summary.json",
        "data/evaluation/review/audit_summary_corrected.json",
        "data/evaluation/review/v3_review_report.md",
        "data/evaluation/review/final_review_report.md",
    ]
    approval_entries: list[dict[str, Any]] = [
        {
            "event": "gold_freeze_approval",
            "approval_source": "explicit user instruction",
            "approved_by_role": "user",
            "approved_at": frozen_at,
            "status": "approved",
            "evaluation_version": GOLD_VERSION,
            "final_candidate_sha256": final_sha,
            "review_process_artifacts": process_artifacts,
            "report_only": "未编造历史审核时间或审核人员身份；仅记录本次冻结实际时间与已知审核产物。",
        }
    ]
    for sample in gold.samples:
        entry: dict[str, Any] = {
            "event": "sample_approved",
            "sample_id": sample.sample_id,
            "status": "approved",
            "split": sample.split.value,
            "question_type": sample.question_type.value,
            "approved_at": frozen_at,
            "approval_source": "explicit user instruction",
        }
        if sample.sample_id in GOLD_CHANGE_REASONS:
            entry["last_changes"] = [GOLD_CHANGE_REASONS[sample.sample_id]]
        approval_entries.append(entry)

    manifest_base: dict[str, Any] = {
        "evaluation_version": GOLD_VERSION,
        "frozen_at": frozen_at,
        "final_candidate": {
            "path": "data/evaluation/evaluation_candidates_final.json",
            "sha256": final_sha,
        },
        "core_git_commit": _git_commit(project_root),
        "counts": {
            "samples": len(gold.samples),
            "dev": len(dev),
            "test": len(test),
            "approved": len(gold.samples),
        },
        "question_type_counts": dict(
            sorted(Counter(sample.question_type.value for sample in gold.samples).items())
        ),
        "development_exposure": exposure,
        "development_exposure_count": len(exposure),
        "template_reuse_class_count": template_count,
        "known_limitations": [
            "共享知识库文档仅作为语料重叠，不属于直接答案泄漏。",
            "开发暴露样本保留且必须全部位于 Dev。",
            "多轮样本正式评估只输入 user 消息，assistant 文本用于审核参考。",
            "Test 结果不得用于任何针对性系统调整；调整后必须重新冻结。",
        ],
        "freeze_policy": (
            "正式评估期间禁止根据 Test 结果调整 RAG、Agent、Prompt、工具、"
            "索引或评估题；任何修改需重新版本化并重新冻结。"
        ),
        "documentation_hashes": {
            str(path.relative_to(project_root)): sha256_file(path)
            for path in sorted((project_root / "data" / "documents").rglob("*.md"))
        },
        "structured_data_hashes": {
            str(path.relative_to(project_root)): sha256_file(path)
            for path in sorted((project_root / "data" / "structured").glob("*.json"))
        },
    }
    return GoldFreezeResult(
        gold=gold,
        dev=dev,
        test=test,
        manifest=manifest_base,
        approval_entries=approval_entries,
        output_paths={},
    )


def write_gold_outputs(
    result: GoldFreezeResult,
    *,
    output_dir: Path,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    gold_path = output / "gold_dataset.json"
    dev_path = output / "gold_dev.json"
    test_path = output / "gold_test.json"
    manifest_path = output / "gold_manifest.json"
    approval_path = output / "review" / "gold_approval_log.jsonl"

    gold_path.write_text(
        json.dumps(result.gold.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    dev_path.write_text(
        json.dumps(
            {"samples": [sample.model_dump(mode="json") for sample in result.dev]},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    test_path.write_text(
        json.dumps(
            {"samples": [sample.model_dump(mode="json") for sample in result.test]},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    approval_path.parent.mkdir(parents=True, exist_ok=True)
    with approval_path.open("w", encoding="utf-8") as file:
        for entry in result.approval_entries:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    manifest = {
        **result.manifest,
        "gold_files": {
            "gold_dataset": {
                "path": "data/evaluation/gold_dataset.json",
                "sha256": sha256_file(gold_path),
            },
            "gold_dev": {
                "path": "data/evaluation/gold_dev.json",
                "sha256": sha256_file(dev_path),
            },
            "gold_test": {
                "path": "data/evaluation/gold_test.json",
                "sha256": sha256_file(test_path),
            },
            "gold_approval_log": {
                "path": "data/evaluation/review/gold_approval_log.jsonl",
                "sha256": sha256_file(approval_path),
            },
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "gold": gold_path,
        "dev": dev_path,
        "test": test_path,
        "manifest": manifest_path,
        "approval_log": approval_path,
    }
