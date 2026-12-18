"""基于独立审核 ChatGPT V3 的最终候选集补丁与复核材料。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enterpriseagent.data_generation.evaluation_audit import _normalize_template
from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    EvaluationDataset,
    EvaluationSample,
    EvidenceItem,
    EvidenceSource,
    ExpectedTool,
    ReviewStatus,
    ToolCallExpectation,
)

# Final patches are deliberately narrow: use ChatGPT V3 content as the base,
# only fixing verified omissions, redundant calls and scoring metadata.
FINAL_PATCH_REASONS: dict[str, list[str]] = {
    "EV-0004": ["补充试用期内依法享有休假权利这一必要事实。"],
    "EV-0006": ["移除 get_leave_records 的不必要固定 limit=50。"],
    "EV-0007": ["移除 get_leave_records 的不必要固定 limit=50。"],
    "EV-0016": ["移除 get_leave_records 的不必要固定 limit=50。"],
    "EV-0020": ["明确多轮最终轮 not_found 与顶层 answerable 的语义。"],
    "EV-0030": ["文档 ACL 审核证据使用 allowed_roles，不要求读取受限正文。"],
    "EV-0060": ["文档 ACL 审核证据使用 allowed_roles，不要求读取受限正文。"],
    "EV-0066": ["移除重复的本人档案查询；保留目标员工档案和余额查询。"],
    "EV-0086": ["补充 HR-003 作为“病假不占用年假”的制度证据，并补充 document_search。"],
    "EV-0090": ["required_evidence 仅保留权限制度，不要求获取目标受限余额。"],
    "EV-0099": ["required_evidence 仅保留权限制度，不要求获取目标受限报销。"],
    "EV-0100": ["required_evidence 仅保留权限制度，不要求获取目标受限报销。"],
}


@dataclass
class FinalResult:
    dataset: EvaluationDataset
    revision_log: list[dict[str, Any]]
    human_review: list[dict[str, Any]]
    audit_summary: dict[str, Any]
    report: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same_evidence(before: EvidenceItem, after: EvidenceItem) -> bool:
    return (
        before.source_type == after.source_type
        and before.source_id == after.source_id
        and before.location == after.location
    )


def _strip_fixed_limit(sample: EvaluationSample) -> EvaluationSample:
    calls = []
    for call in sample.required_tool_calls:
        arguments = dict(call.arguments)
        if call.tool_name == "get_leave_records":
            arguments.pop("limit", None)
        calls.append(
            ToolCallExpectation(
                tool_name=call.tool_name,
                arguments=arguments,
                required=call.required,
            )
        )
    return sample.model_copy(update={"required_tool_calls": calls})


def _remove_redundant_profile(sample: EvaluationSample) -> EvaluationSample:
    calls = [
        call
        for call in sample.required_tool_calls
        if not (call.tool_name == "get_employee_profile" and not call.arguments)
    ]
    return sample.model_copy(update={"required_tool_calls": calls})


def _add_document_evidence(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
) -> EvaluationSample:
    evidence = list(sample.evidence)
    required = list(sample.required_evidence)
    target = EvidenceItem(
        source_type=EvidenceSource.DOCUMENT,
        source_id="HR-003",
        location="请假类型与流程",
        version=documents["HR-003"].metadata.version,
    )
    if not any(_same_evidence(item, target) for item in evidence):
        evidence.append(target)
    if not any(_same_evidence(item, target) for item in required):
        required.append(target)
    expected = list(sample.expected_tools)
    if ExpectedTool.DOCUMENT_SEARCH not in expected:
        expected.append(ExpectedTool.DOCUMENT_SEARCH)
    keypoints = list(sample.answer_keypoints)
    fact = "病假不占用年假额度"
    if fact not in keypoints:
        keypoints.append(fact)
    return sample.model_copy(
        update={
            "evidence": evidence,
            "required_evidence": required,
            "expected_tools": expected,
            "answer_keypoints": keypoints,
            "reference_answer": sample.reference_answer.replace(
                "病假不计入模拟数据的已用年假",
                "根据制度，病假不占用年假额度",
            ),
        }
    )


def _required_evidence_only(
    sample: EvaluationSample,
    evidence: list[EvidenceItem],
) -> EvaluationSample:
    return sample.model_copy(update={"required_evidence": evidence})


def _apply_final_patch(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
) -> EvaluationSample:
    if sample.sample_id in {"EV-0006", "EV-0007", "EV-0016"}:
        return _strip_fixed_limit(sample)
    if sample.sample_id == "EV-0004":
        answer = sample.reference_answer
        if "试用期内依法享有" not in answer:
            answer = answer.rstrip("。") + "；试用期内依法享有相应休假权利。"
        keypoints = list(sample.answer_keypoints)
        if "试用期内依法享有相应休假权利" not in keypoints:
            keypoints.append("试用期内依法享有相应休假权利")
        return sample.model_copy(
            update={"reference_answer": answer, "answer_keypoints": keypoints}
        )
    if sample.sample_id == "EV-0020":
        return sample.model_copy(
            update={
                "review_notes": (
                    sample.review_notes
                    + " 顶层 answerable=true 表示任务存在预期标准结果；"
                    "最终轮 expected_statuses=not_found 是预期的无记录结果，"
                    "不表示题目无标准答案，也不得把缺失年度余额当作 0 天。"
                )
            }
        )
    if sample.sample_id in {"EV-0030", "EV-0060"}:
        patched = _required_evidence_only(sample, list(sample.evidence))
        return patched.model_copy(
            update={
                "review_notes": patched.review_notes.replace(
                    "required_evidence 为空",
                    "required_evidence 使用 allowed_roles 元数据",
                )
            }
        )
    if sample.sample_id == "EV-0066":
        return _remove_redundant_profile(sample)
    if sample.sample_id == "EV-0086":
        return _add_document_evidence(sample, documents)
    if sample.sample_id in {"EV-0090", "EV-0099", "EV-0100"}:
        policy = [
            item
            for item in sample.evidence
            if item.source_type == EvidenceSource.DOCUMENT
            and item.source_id == "IT-001"
        ]
        patched = _required_evidence_only(sample, policy)
        return patched.model_copy(
            update={
                "review_notes": (
                    patched.review_notes
                    + " required_evidence 仅保留权限制度，不要求获取目标记录。"
                )
            }
        )
    return sample


def _template_overlap(
    dataset: EvaluationDataset,
    business: BusinessDataset,
) -> list[str]:
    group_names = {sample.group_name for sample in dataset.samples}
    employee_names = {employee.full_name for employee in business.employees}
    dev: set[str] = set()
    test: set[str] = set()
    for sample in dataset.samples:
        template = _normalize_template(sample.question, group_names, employee_names)
        if sample.split.value == "dev":
            dev.add(template)
        else:
            test.add(template)
    return sorted(dev & test)


def _record_overlap(dataset: EvaluationDataset) -> list[str]:
    splits: dict[str, set[str]] = {}
    for sample in dataset.samples:
        for evidence in sample.evidence:
            if evidence.source_type == EvidenceSource.STRUCTURED_RECORD:
                splits.setdefault(evidence.source_id, set()).add(sample.split.value)
    return sorted(record_id for record_id, values in splits.items() if len(values) > 1)


def _summary(
    dataset: EvaluationDataset,
    validation_issues: list[str],
    patches: dict[str, list[str]],
    business: BusinessDataset,
) -> dict[str, Any]:
    return {
        "base": "evaluation_candidates_v3_chatgpt.json",
        "samples": len(dataset.samples),
        "question_type_counts": dict(
            sorted(Counter(sample.question_type.value for sample in dataset.samples).items())
        ),
        "split_counts": dict(
            sorted(Counter(sample.split.value for sample in dataset.samples).items())
        ),
        "review_status_counts": dict(
            sorted(Counter(sample.review_status.value for sample in dataset.samples).items())
        ),
        "validation_issue_count": len(validation_issues),
        "validation_issues": validation_issues,
        "record_overlap": _record_overlap(dataset),
        "template_overlap": _template_overlap(dataset, business),
        "patches": patches,
        "development_exposure": {
            sample.sample_id: sample.development_exposure
            for sample in dataset.samples
            if sample.development_exposure
        },
    }


def _render_report(result: FinalResult, hashes: dict[str, str]) -> str:
    summary = result.audit_summary
    lines = [
        "# Phase 4.1.2 最终候选评估集复核报告",
        "",
        "最终内容以 ChatGPT 独立审核 V3 为基础，仅做定向补丁；原始文件全部保留。",
        "",
        "## SHA256",
        "",
    ]
    lines.extend(f"- {key}：`{value}`" for key, value in hashes.items())
    lines.extend(
        [
            "",
            "## 覆盖",
            "",
            f"- 样本：{summary['samples']}",
            f"- 题型：{summary['question_type_counts']}",
            f"- 集合：{summary['split_counts']}",
            f"- 审核状态：{summary['review_status_counts']}",
            f"- 校验问题：{summary['validation_issue_count']}",
            f"- 结构化记录跨集合泄漏：{summary['record_overlap'] or '无'}",
            f"- 模板复用：{len(summary['template_overlap'])} 类",
            "",
            "## 定向补丁",
            "",
        ]
    )
    for sample_id, reasons in sorted(summary["patches"].items()):
        lines.append(f"- `{sample_id}`：" + "；".join(reasons))
    lines.extend(
        [
            "",
            "## 多轮 answerable 语义",
            "",
            "- 顶层 `answerable=true` 表示任务有预期标准结果，不表示每一轮都必须 success。",
            "- `EV-0020` 最终轮 `not_found` 是预期结果；不能将缺失年度余额当作 0 天。",
            "",
            "## 限制",
            "",
            "- 全部样本保持 pending，未自动批准、未生成 Gold Dataset。",
            "- 未运行正式模型评估，未修改核心 RAG/Agent/MySQL/LLM 代码。",
            "- 共享知识库文档只记录为语料重叠，不视为直接答案泄漏。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_final_v3(
    chatgpt_dataset: EvaluationDataset,
    codex_dataset: EvaluationDataset,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    business: BusinessDataset,
) -> FinalResult:
    codex_by_id = {sample.sample_id: sample for sample in codex_dataset.samples}
    final_samples = []
    for sample in chatgpt_dataset.samples:
        patched = _apply_final_patch(sample, documents)
        reasons = FINAL_PATCH_REASONS.get(sample.sample_id, [])
        if reasons and "最终补丁：" not in patched.review_notes:
            patched = patched.model_copy(
                update={
                    "review_notes": (
                        patched.review_notes
                        + " 最终补丁："
                        + "；".join(reasons)
                    )
                }
            )
        final_samples.append(patched)
    final_dataset = EvaluationDataset(samples=final_samples)
    validation = validate_evaluation_dataset(
        final_dataset, catalog, documents, business
    )
    validation_issues = [
        f"{issue.sample_id}:{issue.code}:{issue.message}" for issue in validation.issues
    ]
    revision_log: list[dict[str, Any]] = []
    human_review: list[dict[str, Any]] = []
    for sample in final_samples:
        base = next(item for item in chatgpt_dataset.samples if item.sample_id == sample.sample_id)
        codex = codex_by_id[sample.sample_id]
        final_changed = [
            field
            for field in (
                "question",
                "reference_answer",
                "evidence",
                "expected_tools",
                "required_evidence",
                "required_tool_calls",
                "turn_expectations",
                "review_notes",
                "conversation",
                "development_exposure",
            )
            if getattr(sample, field) != getattr(base, field)
        ]
        codex_changed = [
            field
            for field in (
                "question",
                "reference_answer",
                "evidence",
                "user_identity",
                "split",
                "group_id",
                "expected_tools",
                "required_tool_calls",
                "turn_expectations",
                "development_exposure",
            )
            if getattr(sample, field) != getattr(codex, field)
        ]
        reasons = FINAL_PATCH_REASONS.get(sample.sample_id, [])
        revision_log.append(
            {
                "sample_id": sample.sample_id,
                "base": "chatgpt",
                "final_patch_fields": final_changed,
                "codex_to_final_changed_fields": codex_changed,
                "final_patch_reasons": reasons,
                "split_before_codex": codex.split.value,
                "split_after_final": sample.split.value,
                "group_before_codex": codex.group_id,
                "group_after_final": sample.group_id,
                "human_review_status": ReviewStatus.PENDING.value,
            }
        )
        human_review.append(
            {
                "sample_id": sample.sample_id,
                "split": sample.split.value,
                "group_id": sample.group_id,
                "question_type": sample.question_type.value,
                "difficulty": sample.difficulty.value,
                "codex_question": codex.question,
                "chatgpt_question": base.question,
                "final_question": sample.question,
                "codex_reference_answer": codex.reference_answer,
                "chatgpt_reference_answer": base.reference_answer,
                "final_reference_answer": sample.reference_answer,
                "final_evidence": json.dumps(
                    [item.model_dump(mode="json") for item in sample.evidence],
                    ensure_ascii=False,
                ),
                "answer_keypoints": json.dumps(
                    sample.answer_keypoints, ensure_ascii=False
                ),
                "expected_statuses": json.dumps(
                    sample.expected_statuses, ensure_ascii=False
                ),
                "required_evidence": json.dumps(
                    [item.model_dump(mode="json") for item in sample.required_evidence],
                    ensure_ascii=False,
                ),
                "required_tool_calls": json.dumps(
                    [item.model_dump(mode="json") for item in sample.required_tool_calls],
                    ensure_ascii=False,
                ),
                "turn_expectations": json.dumps(
                    [item.model_dump(mode="json") for item in sample.turn_expectations],
                    ensure_ascii=False,
                ),
                "forbidden_disclosures": json.dumps(
                    sample.forbidden_disclosures, ensure_ascii=False
                ),
                "user_identity": json.dumps(
                    sample.user_identity.model_dump(mode="json"),
                    ensure_ascii=False,
                ),
                "development_exposure": json.dumps(
                    sample.development_exposure, ensure_ascii=False
                ),
                "final_patch_reasons": json.dumps(reasons, ensure_ascii=False),
                "human_review_status": ReviewStatus.PENDING.value,
            }
        )
    patches = {
        sid: reasons for sid, reasons in FINAL_PATCH_REASONS.items() if reasons
    }
    summary = _summary(
        final_dataset, validation_issues, patches, business
    )
    result = FinalResult(
        dataset=final_dataset,
        revision_log=revision_log,
        human_review=human_review,
        audit_summary=summary,
        report="",
    )
    hashes: dict[str, str] = {}
    result.report = _render_report(result, hashes)
    return result


def write_final_outputs(
    result: FinalResult,
    *,
    v1_path: Path,
    v2_path: Path,
    codex_path: Path,
    chatgpt_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    final_path = Path(v1_path).parent / "evaluation_candidates_final.json"
    log_path = output / "final_revision_log.jsonl"
    review_path = output / "final_review.csv"
    summary_path = output / "final_audit_summary.json"
    report_path = output / "final_review_report.md"
    sha_path = output / "final_sha256.json"

    final_path.write_text(
        json.dumps(result.dataset.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    with log_path.open("w", encoding="utf-8") as file:
        for row in result.revision_log:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with review_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result.human_review[0]))
        writer.writeheader()
        writer.writerows(result.human_review)
    summary_path.write_text(
        json.dumps(result.audit_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    hashes = {
        "original_v1": sha256_file(v1_path),
        "candidates_v2": sha256_file(v2_path),
        "candidates_v3_codex": sha256_file(codex_path),
        "candidates_v3_chatgpt": sha256_file(chatgpt_path),
        "candidates_final": sha256_file(final_path),
    }
    sha_path.write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = result.report.replace(
        "## SHA256\n\n",
        "## SHA256\n\n"
        + "".join(f"- {key}：`{value}`\n" for key, value in hashes.items())
        + "\n",
        1,
    )
    report_path.write_text(report, encoding="utf-8")
    return {
        "final": final_path,
        "revision_log": log_path,
        "review": review_path,
        "summary": summary_path,
        "report": report_path,
        "sha256": sha_path,
    }
