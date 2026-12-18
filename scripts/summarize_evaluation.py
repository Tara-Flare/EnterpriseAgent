"""汇总多个评分目录的指标。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.metrics import METRICS_VERSION, summarize_scores
from enterpriseagent.evaluation.score_schemas import SampleScore
from enterpriseagent.evaluation.score_storage import (
    SCORE_SCHEMA_VERSION,
    default_score_run_id,
    latest_score_dir,
    load_scores,
    render_score_report,
    sha256_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_SCHEMA_VERSION = "phase4.2.2-summary-v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总已有评分结果")
    parser.add_argument(
        "--run-dirs", required=True, help="逗号分隔的运行目录或评分目录"
    )
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--summary-id", default=None)
    return parser.parse_args(argv)


def _resolve_score_dirs(value: str) -> list[Path]:
    paths = [Path(item.strip()) for item in value.split(",") if item.strip()]
    if not paths:
        raise ValueError("--run-dirs 不能为空")
    output: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if (resolved / "scores.jsonl").exists():
            output.append(resolved)
            continue
        latest = latest_score_dir(resolved)
        if latest is None:
            raise ValueError(f"目录中没有评分结果：{resolved}")
        output.append(latest)
    if len(output) != len(set(output)):
        raise ValueError("评分目录重复")
    return output


def _load_manifest(score_dir: Path) -> dict[str, Any]:
    path = score_dir / "score_manifest.json"
    if not path.exists():
        raise ValueError(f"缺少 score_manifest.json：{score_dir}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCORE_SCHEMA_VERSION:
        raise ValueError(f"不支持的评分清单版本：{payload.get('schema_version')}")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        score_dirs = _resolve_score_dirs(args.run_dirs)
        manifests = [_load_manifest(path) for path in score_dirs]
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"评分汇总输入失败：{error}", file=sys.stderr)
        return 2

    if (
        any(item.get("gold", {}).get("split") == "test" for item in manifests)
        and not args.allow_test
    ):
        print("错误：汇总 Test 评分需要显式 --allow-test", file=sys.stderr)
        return 2

    current_manifest_sha = sha256_file(
        PROJECT_ROOT / "data" / "evaluation" / "gold_manifest.json"
    )
    current_dataset_sha = sha256_file(
        PROJECT_ROOT / "data" / "evaluation" / "gold_dataset.json"
    )
    for manifest, score_dir in zip(manifests, score_dirs, strict=True):
        gold = manifest.get("gold") or {}
        if gold.get("manifest_sha256") != current_manifest_sha:
            print(f"错误：{score_dir} 的 Gold manifest 哈希不匹配", file=sys.stderr)
            return 2
        if gold.get("dataset_sha256") != current_dataset_sha:
            print(f"错误：{score_dir} 的 Gold dataset 哈希不匹配", file=sys.stderr)
            return 2

    scores: list[SampleScore] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        for score_dir in score_dirs:
            for score in load_scores(score_dir):
                key = (score.run_id, score.system_name.value, score.sample_id)
                if key in seen:
                    raise ValueError(
                        f"汇总结果重复：{key[0]}:{key[1]}:{key[2]}"
                    )
                seen.add(key)
                scores.append(score)
    except ValueError as error:
        print(f"评分汇总输入失败：{error}", file=sys.stderr)
        return 2

    summary_id = args.summary_id or default_score_run_id("summary")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else PROJECT_ROOT / "data" / "evaluation" / "scoring_summary" / summary_id
    )
    if output_dir.exists():
        print(f"错误：汇总目录已存在，拒绝覆盖：{output_dir}", file=sys.stderr)
        return 2

    metrics = summarize_scores(scores)
    manifest = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "metrics_schema_version": METRICS_VERSION,
        "summary_id": output_dir.name,
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "score_runs": [
            {
                "score_dir": str(score_dir),
                "score_run_id": item.get("score_run_id"),
                "source_run_id": (item.get("source_run") or {}).get("run_id"),
                "source_results_sha256": (item.get("source_run") or {}).get(
                    "results_sha256"
                ),
                "scored_count": (item.get("source_run") or {}).get("scored_count"),
                "judge": item.get("judge"),
            }
            for item, score_dir in zip(manifests, score_dirs, strict=True)
        ],
        "gold": {
            "manifest_sha256": current_manifest_sha,
            "dataset_sha256": current_dataset_sha,
            "splits": sorted(
                {str((item.get("gold") or {}).get("split")) for item in manifests}
            ),
        },
        "sample_count": len(scores),
    }
    report_manifest = {
        "source_run": {"run_id": "combined", "results_sha256": "multiple"},
        "score_run_id": output_dir.name,
        "scoring_rules_version": "combined",
        "judge": {
            "enabled": any(
                (item.get("judge") or {}).get("enabled") for item in manifests
            ),
            "model": ", ".join(
                sorted(
                    {
                        str((item.get("judge") or {}).get("model"))
                        for item in manifests
                        if (item.get("judge") or {}).get("model")
                    }
                )
            )
            or None,
        },
    }
    output_dir.mkdir(parents=True)
    (output_dir / "summary_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        render_score_report(report_manifest, metrics, scores),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "summary_id": output_dir.name,
                "summary_dir": str(output_dir),
                "score_run_count": len(score_dirs),
                "sample_count": len(scores),
                "strict_task_success_rate": metrics["overall"][
                    "strict_task_success_rate"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"评分汇总失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
