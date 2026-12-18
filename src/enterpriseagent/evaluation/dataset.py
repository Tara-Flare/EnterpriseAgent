"""Gold Dataset 加载、哈希校验、任务选择与运行输入构造。"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    RunInput,
    Scope,
    SystemName,
)
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    DialogueRole,
    EvaluationDataset,
    EvaluationSample,
    EvidenceSource,
    QuestionType,
    ReviewStatus,
)


@dataclass(frozen=True)
class GoldSelection:
    manifest: dict
    split: DatasetSplit
    samples: list[EvaluationSample]


@dataclass(frozen=True)
class RunTask:
    system_name: SystemName
    sample: EvaluationSample
    scope: Scope
    capability_support: CapabilitySupport

    @property
    def key(self) -> str:
        return f"{self.system_name.value}:{self.sample.sample_id}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_path_hashes(project_root: Path, mapping: dict[str, str]) -> None:
    for relative_path, expected in mapping.items():
        path = project_root / relative_path
        if not path.exists():
            raise ValueError(f"Gold 哈希清单文件不存在：{relative_path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Gold 哈希不匹配：{relative_path}")


def _load_split(path: Path, split: DatasetSplit) -> list[EvaluationSample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = [EvaluationSample.model_validate(item) for item in payload["samples"]]
    if any(sample.split != split for sample in samples):
        raise ValueError(f"拆分文件 {path} 包含非 {split.value} 样本")
    if any(sample.review_status != ReviewStatus.APPROVED for sample in samples):
        raise ValueError(f"拆分文件 {path} 存在非 approved 样本")
    ids = [sample.sample_id for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"拆分文件 {path} 存在重复 sample_id")
    return samples


def load_gold_selection(
    project_root: Path,
    *,
    split: DatasetSplit,
    allow_test: bool = False,
    manifest_path: Path | None = None,
) -> GoldSelection:
    if split == DatasetSplit.TEST and not allow_test:
        raise ValueError("Test split 需要显式 --allow-test")
    manifest_path = manifest_path or project_root / "data" / "evaluation" / "gold_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gold_files = manifest.get("gold_files", {})
    _verify_path_hashes(
        project_root,
        {
            item["path"]: item["sha256"]
            for item in gold_files.values()
            if isinstance(item, dict) and "path" in item and "sha256" in item
        },
    )
    _verify_path_hashes(project_root, manifest.get("documentation_hashes", {}))
    _verify_path_hashes(project_root, manifest.get("structured_data_hashes", {}))
    final_info = manifest.get("final_candidate", {})
    if final_info.get("path") and final_info.get("sha256"):
        _verify_path_hashes(
            project_root,
            {final_info["path"]: final_info["sha256"]},
        )

    full_path = project_root / "data" / "evaluation" / "gold_dataset.json"
    full = EvaluationDataset.model_validate_json(full_path.read_text(encoding="utf-8"))
    if len(full.samples) != 100:
        raise ValueError("Gold 完整集必须为 100 题")
    if any(sample.review_status != ReviewStatus.APPROVED for sample in full.samples):
        raise ValueError("Gold 完整集必须全部 approved")

    split_meta = gold_files.get(f"gold_{split.value}", {})
    split_path = project_root / split_meta.get(
        "path", f"data/evaluation/gold_{split.value}.json"
    )
    samples = _load_split(split_path, split)
    expected_count = 30 if split == DatasetSplit.DEV else 70
    if len(samples) != expected_count:
        raise ValueError(f"{split.value} 样本数必须为 {expected_count}")
    full_by_id = {sample.sample_id: sample for sample in full.samples}
    if {sample.sample_id for sample in samples} != {
        sample.sample_id for sample in full.samples if sample.split == split
    }:
        raise ValueError(f"{split.value} 拆分样本 ID 与完整 Gold 不一致")
    for sample in samples:
        if full_by_id[sample.sample_id].model_dump(mode="json") != sample.model_dump(
            mode="json"
        ):
            raise ValueError(f"{split.value} 拆分样本内容与完整 Gold 不一致")
    return GoldSelection(manifest=manifest, split=split, samples=samples)


def is_document_acl_permission(sample: EvaluationSample) -> bool:
    return sample.question_type == QuestionType.PERMISSION and any(
        evidence.source_type == EvidenceSource.DOCUMENT
        and evidence.location == "allowed_roles"
        for evidence in sample.evidence
    )


def in_scope(sample: EvaluationSample, scope: Scope) -> bool:
    if scope == Scope.END_TO_END:
        return True
    if sample.question_type in {
        QuestionType.SINGLE_DOCUMENT,
        QuestionType.CROSS_DOCUMENT,
        QuestionType.UNANSWERABLE,
    }:
        return True
    return is_document_acl_permission(sample)


_SYSTEMS = tuple(SystemName)


def capability_for(
    system_name: SystemName,
    sample: EvaluationSample,
) -> CapabilitySupport:
    qtype = sample.question_type
    doc_acl = is_document_acl_permission(sample)
    if system_name in {SystemName.NAIVE_RAG, SystemName.ADVANCED_RAG}:
        if qtype in {
            QuestionType.SINGLE_DOCUMENT,
            QuestionType.CROSS_DOCUMENT,
            QuestionType.UNANSWERABLE,
        } or doc_acl:
            return CapabilitySupport.SUPPORTED
        if qtype == QuestionType.MULTI_HOP:
            return CapabilitySupport.PARTIAL
        return CapabilitySupport.UNSUPPORTED
    if system_name == SystemName.SINGLE_AGENT:
        if qtype == QuestionType.MULTI_TURN:
            return CapabilitySupport.UNSUPPORTED
        if qtype == QuestionType.MULTI_HOP:
            return CapabilitySupport.PARTIAL
        return CapabilitySupport.SUPPORTED
    if system_name == SystemName.ADAPTIVE_AGENT:
        return CapabilitySupport.SUPPORTED
    return CapabilitySupport.SUPPORTED


def plan_tasks(
    selection: GoldSelection,
    *,
    scope: Scope,
    systems: list[SystemName],
    sample_ids: list[str] | None = None,
    limit: int | None = None,
    seed: int | None = None,
) -> list[RunTask]:
    unknown = [system.value for system in systems if system not in _SYSTEMS]
    if unknown:
        raise ValueError(f"未知系统：{', '.join(unknown)}")
    samples = [sample for sample in selection.samples if in_scope(sample, scope)]
    if sample_ids:
        wanted = set(sample_ids)
        missing = sorted(wanted - {sample.sample_id for sample in samples})
        if missing:
            raise ValueError(f"所选范围内不存在样本：{', '.join(missing)}")
        samples = [sample for sample in samples if sample.sample_id in wanted]
    if seed is not None:
        random.Random(seed).shuffle(samples)
    if limit is not None:
        samples = samples[:limit]
    tasks: list[RunTask] = []
    for system_name in systems:
        for sample in samples:
            tasks.append(
                RunTask(
                    system_name=system_name,
                    sample=sample,
                    scope=scope,
                    capability_support=capability_for(system_name, sample),
                )
            )
    return tasks


def build_run_input(sample: EvaluationSample) -> RunInput:
    if sample.question_type == QuestionType.MULTI_TURN:
        user_messages = [
            turn.content
            for turn in sample.conversation
            if turn.role == DialogueRole.USER
        ]
        if not user_messages or user_messages[-1] != sample.question:
            user_messages.append(sample.question)
        return RunInput(
            employee_id=sample.user_identity.user_id,
            question=sample.question,
            user_messages=user_messages,
        )
    return RunInput(
        employee_id=sample.user_identity.user_id,
        question=sample.question,
        user_messages=[],
    )
