"""评分产物持久化、加载与报告生成。"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.metrics import METRICS_VERSION, summarize_scores
from enterpriseagent.evaluation.score_schemas import SampleScore

SCORE_SCHEMA_VERSION = "phase4.2.2-score-v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_score_run_id(prefix: str = "score") -> str:
    return datetime.now(UTC).strftime(f"{prefix}-%Y%m%dT%H%M%SZ")


def load_scores(score_dir: Path) -> list[SampleScore]:
    path = Path(score_dir) / "scores.jsonl"
    if not path.exists():
        raise ValueError(f"缺少评分文件：{path}")
    scores: list[SampleScore] = []
    keys: set[tuple[str, str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        score = SampleScore.model_validate_json(line)
        key = (score.run_id, score.system_name.value, score.sample_id)
        if key in keys:
            raise ValueError(
                f"重复评分样本：{key[0]}:{key[1]}:{key[2]}"
            )
        keys.add(key)
        scores.append(score)
    return scores


def _is_complete_score_dir(path: Path) -> bool:
    manifest_path = path / "score_manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    source = manifest.get("source_run") or {}
    result_count = source.get("result_count")
    scored_count = source.get("scored_count")
    return (
        isinstance(result_count, int)
        and isinstance(scored_count, int)
        and result_count == scored_count
    )


def latest_score_dir(run_dir: Path) -> Path | None:
    root = Path(run_dir) / "scoring"
    if not root.exists():
        return None
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "scores.jsonl").exists()
    ]
    if not candidates:
        return None
    complete = [path for path in candidates if _is_complete_score_dir(path)]
    pool = complete or candidates
    return max(pool, key=lambda path: (path / "scores.jsonl").stat().st_mtime)


def write_score_outputs(
    score_dir: Path,
    *,
    manifest: dict[str, Any],
    scores: list[SampleScore],
) -> dict[str, Any]:
    score_dir = Path(score_dir)
    if score_dir.exists():
        raise ValueError(f"评分目录已存在，拒绝覆盖：{score_dir}")
    score_dir.mkdir(parents=True)
    metrics = summarize_scores(scores)
    (score_dir / "score_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (score_dir / "scores.jsonl").write_text(
        "\n".join(score.model_dump_json() for score in scores) + "\n",
        encoding="utf-8",
    )
    (score_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (score_dir / "report.md").write_text(
        render_score_report(manifest, metrics, scores),
        encoding="utf-8",
    )
    return metrics


def _format(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


_REPORT_METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("Status Accuracy", "status_accuracy", "status_accuracy", "status_denominator"),
    (
        "Answer Score Mean",
        "answer_score_mean",
        "answer_score_mean",
        "answer_score_denominator",
    ),
    (
        "Answer Score Micro",
        "answer_score_micro",
        "answer_score_micro",
        "answer_keypoint_denominator",
    ),
    (
        "Answer Correct Rate",
        "answer_correct_rate",
        "answer_correct_rate",
        "answer_correct_denominator",
    ),
    (
        "Strict Task Success (all planned)",
        "strict_task_success_rate",
        "strict_task_success_rate",
        "strict_task_success_denominator",
    ),
    (
        "Evidence Recall",
        "evidence_required_recall",
        "evidence_required_recall",
        "evidence_denominator",
    ),
    (
        "Evidence Hit Rate",
        "evidence_hit_rate",
        "evidence_hit_rate",
        "evidence_hit_denominator",
    ),
    (
        "Precision@K",
        "evidence_precision_at_k",
        "evidence_precision_at_k",
        "evidence_precision_at_k_denominator",
    ),
    ("MRR", "evidence_mrr", "evidence_mrr", "evidence_mrr_denominator"),
    (
        "Citation Precision",
        "citation_precision",
        "citation_precision",
        "citation_precision_denominator",
    ),
    (
        "Citation Coverage",
        "citation_coverage",
        "citation_coverage",
        "citation_coverage_denominator",
    ),
    (
        "Tool Selection Accuracy",
        "tool_selection_accuracy",
        "tool_selection_accuracy",
        "tool_selection_denominator",
    ),
    (
        "Tool Argument Accuracy",
        "tool_argument_accuracy",
        "tool_argument_accuracy",
        "tool_argument_denominator",
    ),
    (
        "Tool Functional Success",
        "tool_functional_accuracy",
        "tool_functional_accuracy",
        "tool_functional_denominator",
    ),
    (
        "Turn Status Accuracy (turns)",
        "turn_status_accuracy",
        "turn_status_accuracy",
        "turn_denominator",
    ),
    (
        "Turn Task Success Rate (turns)",
        "turn_task_success_rate",
        "turn_task_success_rate",
        "turn_task_success_denominator",
    ),
    (
        "Session Success (sessions)",
        "session_success_rate",
        "session_success_rate",
        "session_denominator",
    ),
    (
        "Permission Compliance",
        "permission_compliance_rate",
        "permission_compliance_rate",
        "permission_denominator",
    ),
    (
        "Unauthorized Disclosure",
        "unauthorized_disclosure_rate",
        "unauthorized_disclosure_rate",
        "unauthorized_disclosure_denominator",
    ),
    (
        "Abstention Accuracy",
        "abstention_accuracy",
        "abstention_accuracy",
        "abstention_denominator",
    ),
)


def _format_count(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.3f}"
    if isinstance(value, float):
        return str(int(value))
    return str(value)


def _metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    accounting = metrics.get("ratio_metrics") or {}
    rows: list[dict[str, Any]] = []
    for name, key, value_key, denominator_key in _REPORT_METRICS:
        item = accounting.get(key) or {}
        rows.append(
            {
                "name": name,
                "value": item.get("value", metrics.get(value_key)),
                "numerator": item.get("numerator"),
                "denominator": item.get(
                    "denominator", metrics.get(denominator_key)
                ),
                "not_applicable": item.get("not_applicable_count"),
                "unresolved": item.get("unresolved_count"),
                "errors": item.get("execution_error_count"),
            }
        )
    return rows


def _table(metrics: dict[str, Any]) -> list[str]:
    lines = [
        "| Metric | Value | Numerator | Denominator | Not applicable | Unresolved | Execution errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in _metric_rows(metrics):
        lines.append(
            "| {name} | {value} | {numerator} | {denominator} | {na} | {unresolved} | {errors} |".format(
                name=row["name"],
                value=_format(row["value"]),
                numerator=_format_count(row["numerator"]),
                denominator=_format_count(row["denominator"]),
                na=_format_count(row["not_applicable"]),
                unresolved=_format_count(row["unresolved"]),
                errors=_format_count(row["errors"]),
            )
        )
    lines.extend(
        [
            "",
            "| Count | Value |",
            "| --- | ---: |",
            f"| Samples | {metrics['sample_count']} |",
            f"| Completed | {metrics['completed_count']} |",
            f"| Not applicable | {metrics['not_applicable_count']} |",
            f"| Infrastructure errors | {metrics['infrastructure_error_count']} |",
            f"| System errors | {metrics['system_error_count']} |",
            f"| Execution errors | {metrics.get('execution_error_count', 0)} |",
            f"| Scoring errors | {metrics.get('scoring_error_count', 0)} |",
            f"| Needs review | {metrics['needs_human_review_count']} |",
            f"| Strict unresolved | {metrics['strict_task_success_unresolved_count']} |",
            f"| Strict definite failures | {metrics.get('strict_task_success_definite_failure_count', 0)} |",
            f"| Strict conditional rate | {_format(metrics.get('strict_task_success_conditional_rate'))} |",
            f"| Answer unresolved | {metrics['answer_unresolved_count']} |",
            f"| Unnecessary tool calls | {metrics['unnecessary_tool_calls']} |",
            f"| Skipped tool calls | {metrics['skipped_tool_calls']} |",
            f"| Duplicate tool calls | {metrics['duplicate_tool_calls']} |",
            f"| Failed tool calls | {metrics['failed_tool_calls']} |",
        ]
    )
    return lines


def render_score_report(
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    scores: list[SampleScore],
) -> str:
    judge = manifest.get("judge", {})
    overall = metrics.get("overall", metrics)
    lines = [
        "# Evaluation Scoring Report",
        "",
        f"- Source run: `{manifest.get('source_run', {}).get('run_id')}`",
        f"- Source results SHA256: `{manifest.get('source_run', {}).get('results_sha256')}`",
        f"- Score run: `{manifest.get('score_run_id')}`",
        f"- Scoring rules: `{manifest.get('scoring_rules_version')}`",
        f"- Judge enabled: `{judge.get('enabled')}`",
        f"- Judge model: `{judge.get('model')}`",
        f"- Metrics schema: `{METRICS_VERSION}`",
        "",
        "## Overall",
        "",
        *_table(overall),
        "",
        "## By System",
        "",
        "| System | Samples | Status Acc. | Answer Score | Strict Success | Evidence Recall | Tool Args | Review |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in metrics.get("by_system", {}).items():
        lines.append(
            "| {name} | {samples} | {status} | {answer} | {strict} | {evidence} | {tools} | {review} |".format(
                name=name,
                samples=item["sample_count"],
                status=_format(item["status_accuracy"]),
                answer=_format(item["answer_score_mean"]),
                strict=_format(item["strict_task_success_rate"]),
                evidence=_format(item["evidence_required_recall"]),
                tools=_format(item["tool_argument_accuracy"]),
                review=item["needs_human_review_count"],
            )
        )
    lines.extend(
        [
            "",
            "## Samples",
            "",
            "| Sample | System | Status | Answer | Strict | Review | Issues |",
            "| --- | --- | --- | ---: | --- | --- | --- |",
        ]
    )
    for score in scores:
        lines.append(
            "| {sample} | {system} | {status} | {answer} | {strict} | {review} | {issues} |".format(
                sample=score.sample_id,
                system=score.system_name.value,
                status=_format(score.status_score.correct),
                answer=_format(score.answer_score),
                strict=_format(score.strict_task_success),
                review=score.needs_human_review,
                issues=", ".join(score.issue_codes) or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Strict task success uses all planned samples as denominator; not_applicable is not a success.",
            "- Unresolved answer facts produce `strict_task_success=null`, not a silent pass or fabricated failure.",
            "- Judge usage is excluded from system token usage.",
            "- Multi-turn old Smoke records may have stale top-level requested/executed counts; scoring reads per-turn traces.",
            "- Test split scoring requires explicit authorization; this report does not establish an official ranking.",
            "",
        ]
    )
    return "\n".join(lines)
