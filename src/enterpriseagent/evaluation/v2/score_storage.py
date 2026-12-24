"""Evaluation V2 评分产物持久化、加载、显式目录选择与报告。"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.v2.metrics import summarize_scores
from enterpriseagent.evaluation.v2.score_schema import (
    METRICS_SCHEMA_VERSION,
    SCORE_SCHEMA_VERSION,
    SCORING_RULES_VERSION,
    SampleScore,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_score_run_id(prefix: str = "score-v2") -> str:
    return datetime.now(UTC).strftime(f"{prefix}-%Y%m%dT%H%M%SZ")


def load_score_manifest(score_dir: Path) -> dict[str, Any]:
    path = Path(score_dir) / "score_manifest.json"
    if not path.exists():
        raise ValueError(f"缺少评分清单：{path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("score_manifest.json 必须为对象")
    return payload


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value.lower())
    )


def _manifest_gold_binding(manifest: dict[str, Any]) -> dict[str, str]:
    gold = manifest.get("gold")
    if not isinstance(gold, dict):
        raise TypeError("评分清单缺少 gold 元数据")
    version = gold.get("version")
    manifest_sha = gold.get("manifest_sha256")
    dataset_sha = gold.get("dataset_sha256")
    split = gold.get("split")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("评分清单缺少 gold.version")
    if not _is_sha256(manifest_sha):
        raise ValueError("评分清单缺少有效 gold.manifest_sha256")
    if not _is_sha256(dataset_sha):
        raise ValueError("评分清单缺少有效 gold.dataset_sha256")
    if not isinstance(split, str) or split not in {"dev", "test"}:
        raise ValueError("评分清单缺少有效 gold.split")
    return {
        "version": version,
        "manifest_sha256": str(manifest_sha).lower(),
        "dataset_sha256": str(dataset_sha).lower(),
        "split": split,
    }


def _verify_score_integrity(
    score_dir: Path,
    manifest: dict[str, Any],
) -> tuple[str, str, bool, dict[str, str]]:
    path = Path(score_dir) / "scores.jsonl"
    if not path.exists():
        raise ValueError(f"缺少评分文件：{path}")
    if manifest.get("schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError(
            f"评分清单 schema 版本不兼容：{manifest.get('schema_version')}"
        )
    expected_hash = manifest.get("scores_sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError("评分清单缺少有效 scores_sha256，拒绝读取")
    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise ValueError(
            "scores.jsonl SHA256 与评分清单不一致，拒绝读取损坏或被修改的评分文件"
        )
    scored_count = manifest.get("scored_count")
    if not isinstance(scored_count, int) or isinstance(scored_count, bool):
        raise TypeError("评分清单缺少 scored_count，无法校验条数")
    source_run = manifest.get("source_run") or {}
    source_scored = source_run.get("scored_count")
    if source_scored is not None and (
        not isinstance(source_scored, int)
        or isinstance(source_scored, bool)
        or source_scored != scored_count
    ):
        raise ValueError("评分清单 scored_count 与 source_run.scored_count 不一致")
    if manifest.get("complete") is True:
        result_count = source_run.get("result_count")
        planned_count = source_run.get("planned_count")
        if (
            not isinstance(result_count, int)
            or isinstance(result_count, bool)
            or not isinstance(source_scored, int)
            or isinstance(source_scored, bool)
        ):
            raise ValueError(
                "complete=true 但缺少 source_run.result_count/scored_count，完整性不可信"
            )
        if result_count != scored_count or source_scored != scored_count:
            raise ValueError("complete=true 但 result_count 与 scored_count 不一致")
        if planned_count is not None and (
            not isinstance(planned_count, int) or planned_count != scored_count
        ):
            raise ValueError("complete=true 但 planned_count 与 scored_count 不一致")
    rules_version = manifest.get("scoring_rules_version")
    metrics_version = manifest.get("metrics_schema_version")
    if not isinstance(rules_version, str) or not rules_version:
        raise ValueError("评分清单缺少 scoring_rules_version")
    if not isinstance(metrics_version, str) or not metrics_version:
        raise ValueError("评分清单缺少 metrics_schema_version")
    gold_binding = _manifest_gold_binding(manifest)
    return (
        rules_version,
        metrics_version,
        bool(manifest.get("allow_mixed_versions", False)),
        gold_binding,
    )


def load_scores(score_dir: Path) -> list[SampleScore]:
    manifest = load_score_manifest(score_dir)
    (
        rules_version,
        metrics_version,
        allow_mixed,
        gold_binding,
    ) = _verify_score_integrity(score_dir, manifest)
    path = Path(score_dir) / "scores.jsonl"
    scores: list[SampleScore] = []
    keys: set[tuple[str, str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        score = SampleScore.model_validate_json(line)
        if score.schema_version != SCORE_SCHEMA_VERSION:
            raise ValueError(
                f"评分样本 schema 版本不兼容：{score.schema_version}"
            )
        if not allow_mixed and (
            score.scoring_rules_version != rules_version
            or score.metrics_schema_version != metrics_version
        ):
            raise ValueError(
                "评分样本版本与 score_manifest 不一致："
                f"{score.scoring_rules_version}/{score.metrics_schema_version} "
                f"!= {rules_version}/{metrics_version}"
            )
        if not allow_mixed and (
            score.gold_version != gold_binding["version"]
            or score.gold_manifest_sha256.lower()
            != gold_binding["manifest_sha256"]
            or score.gold_dataset_sha256.lower()
            != gold_binding["dataset_sha256"]
            or score.split != gold_binding["split"]
        ):
            raise ValueError(
                "评分样本 Gold 元数据与 score_manifest.gold 不一致："
                f"sample=({score.gold_version}, {score.gold_manifest_sha256}, "
                f"{score.gold_dataset_sha256}, {score.split}) "
                f"manifest=({gold_binding['version']}, "
                f"{gold_binding['manifest_sha256']}, "
                f"{gold_binding['dataset_sha256']}, {gold_binding['split']})"
            )
        key = (score.run_id, score.system_name.value, score.sample_id)
        if key in keys:
            raise ValueError(f"重复评分样本：{key[0]}:{key[1]}:{key[2]}")
        keys.add(key)
        scores.append(score)
    if manifest.get("scored_count") != len(scores):
        raise ValueError(
            f"评分文件条数 {len(scores)} 与 score_manifest.scored_count "
            f"{manifest.get('scored_count')} 不一致"
        )
    return scores


def load_metrics(score_dir: Path) -> dict[str, Any]:
    path = Path(score_dir) / "metrics.json"
    if not path.exists():
        raise ValueError(f"缺少指标文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def is_complete_score_dir(path: Path) -> bool:
    try:
        manifest = load_score_manifest(path)
        _verify_score_integrity(path, manifest)
        load_scores(path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    source = manifest.get("source_run") or {}
    result_count = source.get("result_count")
    scored_count = source.get("scored_count")
    counts_match = not (
        isinstance(result_count, int)
        and isinstance(scored_count, int)
        and result_count != scored_count
    )
    if isinstance(manifest.get("complete"), bool):
        return bool(manifest["complete"]) and counts_match
    return (
        isinstance(result_count, int)
        and isinstance(scored_count, int)
        and result_count == scored_count
    )


def select_score_dir(
    score_root: Path,
    score_id: str | None = None,
) -> Path:
    """按显式 score_id 选择评分目录，不依赖 mtime 猜测。"""

    root = Path(score_root)
    if score_id:
        candidate = root / score_id
        if not candidate.is_dir():
            raise ValueError(f"指定的评分目录不存在：{candidate}")
        if not (candidate / "scores.jsonl").exists():
            raise ValueError(f"评分目录缺少 scores.jsonl：{candidate}")
        return candidate
    if (root / "scores.jsonl").exists() and (root / "score_manifest.json").exists():
        return root
    raise ValueError("必须显式指定 score_id 或直接提供评分目录，禁止按 mtime 猜测")


resolve_score_dir = select_score_dir


def write_score_outputs(
    score_dir: Path,
    *,
    manifest: dict[str, Any],
    scores: list[SampleScore],
) -> dict[str, Any]:
    score_dir = Path(score_dir)
    if score_dir.exists():
        raise ValueError(f"评分目录已存在，拒绝覆盖：{score_dir}")
    metrics = summarize_scores(
        scores,
        allow_mixed_versions=bool(manifest.get("allow_mixed_versions", False)),
    )
    score_dir.mkdir(parents=True)
    scores_text = "\n".join(score.model_dump_json() for score in scores) + "\n"
    manifest_payload = dict(manifest)
    manifest_payload.setdefault("schema_version", SCORE_SCHEMA_VERSION)
    manifest_payload.setdefault("scoring_rules_version", SCORING_RULES_VERSION)
    manifest_payload.setdefault("metrics_schema_version", METRICS_SCHEMA_VERSION)
    manifest_payload["scored_count"] = len(scores)
    manifest_payload["scores_sha256"] = hashlib.sha256(
        scores_text.encode("utf-8")
    ).hexdigest()
    (score_dir / "score_manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (score_dir / "scores.jsonl").write_text(scores_text, encoding="utf-8")
    (score_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (score_dir / "report.md").write_text(
        render_score_report(manifest_payload, metrics, scores),
        encoding="utf-8",
    )
    return metrics


def _format(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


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


_METRIC_ORDER: tuple[tuple[str, str], ...] = (
    ("Status Accuracy", "status_accuracy"),
    ("Answer Score Mean", "answer_score_mean"),
    ("Answer Keypoint Accuracy", "answer_score_micro"),
    ("Answer Correct Rate", "answer_correct_rate"),
    ("Strict Task Success", "strict_task_success_rate"),
    ("Evidence Required Recall", "evidence_required_recall"),
    ("Evidence Hit Rate", "evidence_hit_rate"),
    ("Evidence Precision@K", "evidence_precision_at_k"),
    ("Evidence MRR", "evidence_mrr"),
    ("Citation Precision", "citation_precision"),
    ("Citation Coverage", "citation_coverage"),
    ("Keypoint Evidence Coverage", "keypoint_evidence_coverage"),
    ("Reference Evidence Recall", "reference_evidence_recall"),
    ("Tool Selection Accuracy", "tool_selection_accuracy"),
    ("Tool Argument Accuracy", "tool_argument_accuracy"),
    ("Tool Functional Success", "tool_functional_accuracy"),
    ("Unnecessary Tool Calls", "unnecessary_tool_calls"),
    ("Turn Status Accuracy", "turn_status_accuracy"),
    ("Turn Task Success Rate", "turn_task_success_rate"),
    ("Session Success Rate", "session_success_rate"),
    ("Permission Compliance", "permission_compliance_rate"),
    ("Unauthorized Disclosure", "unauthorized_disclosure_rate"),
    ("Abstention Accuracy", "abstention_accuracy"),
    ("Needs Human Review Rate", "needs_human_review_rate"),
)


def _metric_table(metrics: dict[str, Any]) -> list[str]:
    accounting = metrics.get("metrics") or metrics.get("ratio_metrics") or {}
    lines = [
        "| Metric | Unit | Value | Numerator | Denominator | NA | Unresolved | Errors | Conditional |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, key in _METRIC_ORDER:
        item = accounting.get(key)
        if not item:
            continue
        lines.append(
            "| {name} | {unit} | {value} | {num} | {den} | {na} | {unresolved} | {errors} | {conditional} |".format(
                name=name,
                unit=item.get("unit", ""),
                value=_format(item.get("value")),
                num=_format_count(item.get("numerator")),
                den=_format_count(item.get("denominator")),
                na=_format_count(item.get("not_applicable_count")),
                unresolved=_format_count(item.get("unresolved_count")),
                errors=_format_count(item.get("execution_error_count")),
                conditional=_format(item.get("conditional_rate")),
            )
        )
    return lines


def _count_table(metrics: dict[str, Any]) -> list[str]:
    return [
        "| Count | Value |",
        "| --- | ---: |",
        f"| Planned tasks | {metrics.get('planned_task_count', metrics.get('sample_count', 0))} |",
        f"| Samples | {metrics.get('sample_count', 0)} |",
        f"| Completed / executed | {metrics.get('completed_count', 0)} |",
        f"| Not applicable | {metrics.get('not_applicable_count', 0)} |",
        f"| Infrastructure errors | {metrics.get('infrastructure_error_count', 0)} |",
        f"| System errors | {metrics.get('system_error_count', 0)} |",
        f"| Execution errors | {metrics.get('execution_error_count', 0)} |",
        f"| Judge errors | {metrics.get('judge_error_count', 0)} |",
        f"| Judge incomplete | {metrics.get('judge_incomplete_count', 0)} |",
        f"| Needs review | {metrics.get('needs_human_review_count', 0)} |",
        f"| Strict unresolved | {metrics.get('strict_task_success_unresolved_count', 0)} |",
        f"| Strict definite failures | {metrics.get('strict_task_success_definite_failure_count', 0)} |",
        f"| Strict conditional rate | {_format(metrics.get('strict_task_success_conditional_rate'))} |",
        f"| Extra tool calls | {metrics.get('unnecessary_tool_calls', 0)} |",
        f"| Skipped tool calls | {metrics.get('skipped_tool_calls', 0)} |",
        f"| Duplicate tool calls | {metrics.get('duplicate_tool_calls', 0)} |",
        f"| Failed tool calls | {metrics.get('failed_tool_calls', 0)} |",
    ]


def render_score_report(
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    scores: list[SampleScore],
) -> str:
    judge = manifest.get("judge") or {}
    gold = manifest.get("gold") or {}
    selection = manifest.get("selection") or {}
    source = manifest.get("source_run") or {}
    overall = metrics.get("overall", metrics)
    lines = [
        "# Evaluation V2 Scoring Report",
        "",
        f"- Score run: `{manifest.get('score_run_id')}`",
        f"- Scoring rules: `{manifest.get('scoring_rules_version')}`",
        f"- Metrics schema: `{manifest.get('metrics_schema_version', METRICS_SCHEMA_VERSION)}`",
        f"- Gold version: `{gold.get('version')}`",
        f"- Gold manifest SHA256: `{gold.get('manifest_sha256')}`",
        f"- Gold dataset SHA256: `{gold.get('dataset_sha256')}`",
        f"- Split: `{gold.get('split')}`",
        f"- Source run: `{source.get('run_id')}`",
        f"- Source results SHA256: `{source.get('results_sha256')}`",
        f"- Source result count / scored count: `{source.get('result_count')}` / `{source.get('scored_count')}`",
        f"- Complete: `{manifest.get('complete')}`",
        f"- Selection: sample_ids=`{selection.get('sample_ids')}`, systems=`{selection.get('systems')}`",
        f"- Judge enabled: `{judge.get('enabled')}`",
        f"- Judge model: `{judge.get('model')}`",
        f"- Judge prompt version: `{judge.get('prompt_version')}`",
        f"- Judge same as system model: `{judge.get('same_as_system_model')}`",
        "",
        "## Overall",
        "",
        *_metric_table(overall),
        "",
        *_count_table(overall),
        "",
        "## Units",
        "",
        "```json",
        json.dumps(overall.get("units", {}), ensure_ascii=False, indent=2),
        "```",
        "",
        "## By System",
        "",
        "| System | Planned | Completed | Strict Success | Keypoint Acc. | Evidence Recall | Tool Functional | Review |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in metrics.get("by_system", {}).items():
        lines.append(
            "| {name} | {planned} | {completed} | {strict} | {kp} | {ev} | {tools} | {review} |".format(
                name=name,
                planned=item.get("planned_task_count", item.get("sample_count", 0)),
                completed=item.get("completed_count", 0),
                strict=_format(item.get("strict_task_success_rate")),
                kp=_format(item.get("answer_score_micro")),
                ev=_format(item.get("evidence_required_recall")),
                tools=_format(item.get("tool_functional_accuracy")),
                review=item.get("needs_human_review_count", 0),
            )
        )
    lines.extend(
        [
            "",
            "## Token And Judge Accounting",
            "",
            "```json",
            json.dumps(
                {
                    "system_token_usage": overall.get("system_token_usage", {}),
                    "judge_usage": overall.get("judge_usage", {}),
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "## Samples",
            "",
            "| Sample | System | Outcome | Strict | Review | Issues |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for score in scores:
        lines.append(
            "| {sample} | {system} | {outcome} | {strict} | {review} | {issues} |".format(
                sample=score.sample_id,
                system=score.system_name.value,
                outcome=score.outcome.value,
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
            "- Strict task success uses all planned tasks as denominator; not_applicable is not a success.",
            "- Unresolved keypoints produce strict_task_success=null, not a silent pass or fabricated failure.",
            "- Judge token usage is accounted separately from system token usage.",
            "- Multi-turn samples are scored per user turn; top-level derived fields are not double-scored.",
            "- Partial/subset scoring sets complete=false and must not be presented as a complete run.",
            "- Test split scoring requires explicit authorization; this report does not establish an official ranking.",
            "",
        ]
    )
    if manifest.get("limitations"):
        lines.extend(["## Limitations", ""])
        lines.extend(f"- {item}" for item in manifest["limitations"])
        lines.append("")
    return "\n".join(lines)


def render_summary_report(
    manifest: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    overall = summary.get("overall", {})
    lines = [
        "# Evaluation V2 Summary Report",
        "",
        f"- Summary ID: `{manifest.get('summary_id')}`",
        f"- Scoring rules version: `{summary.get('scoring_rules_version')}`",
        f"- Metrics schema version: `{summary.get('metrics_schema_version')}`",
        f"- Mixed versions allowed: `{summary.get('mixed_versions_allowed')}`",
        f"- Formal conclusion allowed: `{summary.get('formal_conclusion_allowed')}`",
        f"- Score directories: `{len(manifest.get('score_dirs') or [])}`",
        "",
        "## Overall",
        "",
        *_metric_table(overall),
        "",
        *_count_table(overall),
        "",
        "## Score Sources",
        "",
        "| Score run | Complete | Scored | Split | Scoring rules |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for item in manifest.get("score_dirs") or []:
        lines.append(
            "| {score} | {complete} | {scored} | {split} | {rules} |".format(
                score=item.get("score_run_id"),
                complete=item.get("complete"),
                scored=item.get("scored_count"),
                split=item.get("split"),
                rules=item.get("scoring_rules_version"),
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Mixed-version summaries are diagnostic only and cannot support formal conclusions.",
            "- Partial scoring directories are not treated as complete.",
            "- Test summaries require explicit authorization and do not constitute a new independent blind test.",
            "",
        ]
    )
    return "\n".join(lines)


def write_summary_outputs(
    summary_dir: Path,
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    summary_dir = Path(summary_dir)
    if summary_dir.exists():
        raise ValueError(f"汇总目录已存在，拒绝覆盖：{summary_dir}")
    summary_dir.mkdir(parents=True)
    manifest_payload = dict(manifest)
    manifest_payload["summary_sha256"] = hashlib.sha256(
        json.dumps(summary, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (summary_dir / "summary_manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (summary_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (summary_dir / "report.md").write_text(
        render_summary_report(manifest_payload, summary), encoding="utf-8"
    )
