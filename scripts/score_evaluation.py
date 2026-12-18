"""对已有评估运行结果做离线评分。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.dataset import load_gold_selection
from enterpriseagent.evaluation.judge import (
    JUDGE_PROMPT_VERSION,
    JUDGE_TEMPERATURE,
    JudgeConfig,
    JudgeFactVerdict,
    LLMJudge,
    ReusedJudge,
    judge_prompt_sha256,
)
from enterpriseagent.evaluation.metrics import METRICS_VERSION
from enterpriseagent.evaluation.schemas import SystemName
from enterpriseagent.evaluation.score_schemas import FactMethod
from enterpriseagent.evaluation.score_storage import (
    SCORE_SCHEMA_VERSION,
    default_score_run_id,
    load_scores,
    sha256_file,
    write_score_outputs,
)
from enterpriseagent.evaluation.scoring import score_sample
from enterpriseagent.schemas.evaluation import DatasetSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORING_RULES_VERSION = "phase4.2.3-scoring-v3"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对已有 Gold 评估结果离线评分")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--systems", default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--judge", action="store_true", help="启用独立 LLM Judge")
    parser.add_argument("--no-judge", action="store_true", help="仅使用确定性规则")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument(
        "--reuse-judge-from",
        default=None,
        help="逗号分隔的历史评分目录；仅在模型、Prompt、Gold 与输入哈希一致时复用",
    )
    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=6144,
        help="Judge 单次结构化输出最大 Token 数",
    )
    parser.add_argument(
        "--judge-max-consecutive-errors",
        type=int,
        default=2,
        help="连续 Judge 调用出错达到该次数时停止并返回错误",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--score-id", default=None)
    args = parser.parse_args(argv)
    if args.judge and args.no_judge:
        parser.error("--judge 与 --no-judge 不能同时使用")
    if args.judge_model and not args.judge:
        parser.error("--judge-model 需要同时指定 --judge")
    if args.reuse_judge_from and not args.judge:
        parser.error("--reuse-judge-from 需要同时指定 --judge")
    if args.judge_max_tokens < 1:
        parser.error("--judge-max-tokens 必须为正整数")
    if args.judge_max_consecutive_errors < 1:
        parser.error("--judge-max-consecutive-errors 必须为正整数")
    return args


def _parse_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ValueError(f"缺少运行结果：{path}")
    results: list[dict[str, Any]] = []
    keys: set[tuple[str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError("results.jsonl 存在非对象记录")
        key = (str(payload.get("system_name")), str(payload.get("sample_id")))
        if key in keys:
            raise ValueError(f"重复运行记录：{key[0]}:{key[1]}")
        keys.add(key)
        results.append(payload)
    return results


def _load_reuse_caches(
    paths: list[str],
    *,
    judge_model: str,
    max_tokens: int,
    temperature: float,
    results_sha: str,
    gold_manifest_sha: str,
    gold_dataset_sha: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    caches: dict[tuple[str, str], dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for raw in paths:
        score_dir = Path(raw).resolve()
        manifest_path = score_dir / "score_manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"复用来源缺少 score_manifest.json：{score_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        judge_info = manifest.get("judge") or {}
        source_run = manifest.get("source_run") or {}
        gold = manifest.get("gold") or {}
        reasons: list[str] = []
        if manifest.get("schema_version") != SCORE_SCHEMA_VERSION:
            reasons.append("score schema 版本不一致")
        if not judge_info.get("enabled"):
            reasons.append("来源未启用 Judge")
        if judge_info.get("model") != judge_model:
            reasons.append("Judge 模型不一致")
        if judge_info.get("prompt_version") != JUDGE_PROMPT_VERSION:
            reasons.append("Judge Prompt 版本不一致")
        if judge_info.get("prompt_sha256") != judge_prompt_sha256():
            reasons.append("Judge Prompt 哈希不一致")
        if judge_info.get("max_tokens") != max_tokens:
            reasons.append("Judge 输出上限不一致")
        if judge_info.get("temperature") != temperature:
            reasons.append("Judge 温度参数不一致")
        if source_run.get("results_sha256") != results_sha:
            reasons.append("源 results.jsonl 哈希不一致")
        if gold.get("manifest_sha256") != gold_manifest_sha:
            reasons.append("Gold manifest 哈希不一致")
        if gold.get("dataset_sha256") != gold_dataset_sha:
            reasons.append("Gold dataset 哈希不一致")
        if reasons:
            sources.append(
                {
                    "score_dir": str(score_dir),
                    "reused": False,
                    "skipped_reasons": reasons,
                }
            )
            continue
        loaded = load_scores(score_dir)
        reused_keys: list[str] = []
        for score in loaded:
            if not score.judge_usage.used:
                continue
            verdicts: dict[str, JudgeFactVerdict] = {}
            for index, fact in enumerate(score.facts, start=1):
                if fact.method != FactMethod.LLM_JUDGE:
                    continue
                verdicts[fact.keypoint] = JudgeFactVerdict(
                    index=index,
                    verdict=fact.verdict,
                    evidence_span=fact.evidence_span,
                    reason=fact.reason,
                )
            if not verdicts:
                continue
            key = (score.system_name.value, score.sample_id)
            caches[key] = {
                "verdicts": verdicts,
                "usage": score.judge_usage,
                "unsupported_claims": score.unsupported_claims,
                "critical_errors": score.critical_errors,
                "score_dir": str(score_dir),
            }
            reused_keys.append(f"{key[0]}:{key[1]}")
        sources.append(
            {
                "score_dir": str(score_dir),
                "score_run_id": manifest.get("score_run_id"),
                "reused": True,
                "model": judge_info.get("model"),
                "prompt_version": judge_info.get("prompt_version"),
                "prompt_sha256": judge_info.get("prompt_sha256"),
                "max_tokens": judge_info.get("max_tokens"),
                "temperature": judge_info.get("temperature"),
                "source_results_sha256": source_run.get("results_sha256"),
                "scoring_rules_version": manifest.get("scoring_rules_version"),
                "sample_keys": sorted(reused_keys),
            }
        )
    return caches, sources


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        print(f"错误：缺少运行清单 {manifest_path}", file=sys.stderr)
        return 2
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = run_manifest.get("config") or {}
    split = DatasetSplit(str(config.get("split") or "dev"))
    if split == DatasetSplit.TEST and not args.allow_test:
        print("错误：Test split 评分需要显式 --allow-test", file=sys.stderr)
        return 2
    results_path = run_dir / "results.jsonl"
    try:
        results = _load_results(results_path)
        selection = load_gold_selection(
            PROJECT_ROOT,
            split=split,
            allow_test=args.allow_test,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"评分输入校验失败：{error}", file=sys.stderr)
        return 2

    current_manifest_sha = sha256_file(
        PROJECT_ROOT / "data" / "evaluation" / "gold_manifest.json"
    )
    current_dataset_sha = sha256_file(
        PROJECT_ROOT / "data" / "evaluation" / "gold_dataset.json"
    )
    gold_info = run_manifest.get("gold") or {}
    if gold_info.get("manifest_sha256") != current_manifest_sha:
        print("错误：运行清单的 Gold manifest 哈希与当前 Gold 不一致", file=sys.stderr)
        return 2
    if gold_info.get("dataset_sha256") != current_dataset_sha:
        print("错误：运行清单的 Gold dataset 哈希与当前 Gold 不一致", file=sys.stderr)
        return 2

    by_id = {sample.sample_id: sample for sample in selection.samples}
    sample_ids = _parse_csv(args.sample_ids)
    systems = _parse_csv(args.systems)
    unknown_systems = [
        item
        for item in systems or []
        if item not in {system.value for system in SystemName}
    ]
    if unknown_systems:
        print(f"错误：未知系统 {', '.join(unknown_systems)}", file=sys.stderr)
        return 2
    if sample_ids:
        missing = sorted(set(sample_ids) - set(by_id))
        if missing:
            print(f"错误：Dev Gold 中不存在样本 {', '.join(missing)}", file=sys.stderr)
            return 2

    selected: list[tuple[dict[str, Any], Any]] = []
    expected_run_id = str(run_manifest.get("run_id") or "")
    known_systems = {system.value for system in SystemName}
    for payload in results:
        sid = str(payload.get("sample_id") or "")
        system = str(payload.get("system_name") or "")
        if str(payload.get("run_id") or "") != expected_run_id:
            print(f"错误：样本 {sid} 的 run_id 与清单不一致", file=sys.stderr)
            return 2
        if system not in known_systems:
            print(f"错误：样本 {sid} 的系统名未知：{system}", file=sys.stderr)
            return 2
        if sample_ids and sid not in sample_ids:
            continue
        if systems and system not in systems:
            continue
        if sid not in by_id:
            print(f"错误：运行记录包含未知样本 {sid}", file=sys.stderr)
            return 2
        if str(payload.get("split")) != split.value:
            print(f"错误：样本 {sid} 的 split 与运行清单不一致", file=sys.stderr)
            return 2
        selected.append((payload, by_id[sid]))
    if not selected:
        print("错误：没有可评分记录", file=sys.stderr)
        return 2

    judge = None
    judge_model = None
    same_model = False
    retry_limit = None
    reuse_caches: dict[tuple[str, str], dict[str, Any]] = {}
    reuse_sources: list[dict[str, Any]] = []
    if args.judge:
        from enterpriseagent.config import get_settings
        from enterpriseagent.llm.client import LLMClient

        settings = get_settings()
        judge_model = args.judge_model or settings.llm_model
        same_model = judge_model == settings.llm_model
        retry_limit = settings.llm_max_retries
        judge = LLMJudge(
            LLMClient(settings=settings),
            JudgeConfig(
                enabled=True,
                model=judge_model,
                prompt_version=JUDGE_PROMPT_VERSION,
                max_tokens=args.judge_max_tokens,
            ),
        )
        if args.reuse_judge_from:
            reuse_paths = [
                item.strip()
                for item in args.reuse_judge_from.split(",")
                if item.strip()
            ]
            try:
                reuse_caches, reuse_sources = _load_reuse_caches(
                    reuse_paths,
                    judge_model=judge_model,
                    max_tokens=args.judge_max_tokens,
                    temperature=JUDGE_TEMPERATURE,
                    results_sha=sha256_file(results_path),
                    gold_manifest_sha=current_manifest_sha,
                    gold_dataset_sha=current_dataset_sha,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                print(f"Judge 复用校验失败：{error}", file=sys.stderr)
                return 2

    score_run_id = args.score_id or default_score_run_id(
        "score-judge" if args.judge else "score"
    )
    score_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else run_dir / "scoring" / score_run_id
    )
    if score_dir.exists():
        print(f"错误：评分目录已存在，拒绝覆盖：{score_dir}", file=sys.stderr)
        return 2

    scores = []
    reused_samples: list[dict[str, Any]] = []
    consecutive_judge_errors = 0
    for payload, sample in selected:
        sample_judge = judge
        reused_wrapper: ReusedJudge | None = None
        cache_key = (str(payload.get("system_name")), sample.sample_id)
        if judge is not None and cache_key in reuse_caches:
            cache = reuse_caches[cache_key]
            reused_wrapper = ReusedJudge(
                verdicts_by_keypoint=cache["verdicts"],
                cached_usage=cache["usage"],
                unsupported_claims=cache["unsupported_claims"],
                critical_errors=cache["critical_errors"],
                fallback=judge,
                model=judge_model or "",
                max_tokens=args.judge_max_tokens,
            )
            sample_judge = reused_wrapper
        score = score_sample(sample, payload, judge=sample_judge)
        if reused_wrapper is not None and reused_wrapper.reused:
            reused_samples.append(
                {
                    "system_name": score.system_name.value,
                    "sample_id": score.sample_id,
                    "source_score_dir": reuse_caches[cache_key]["score_dir"],
                    "judge_calls": score.judge_usage.calls,
                    "judge_total_tokens": score.judge_usage.total_tokens,
                    "judge_latency_ms": score.judge_usage.latency_ms,
                }
            )
        if score.judge_usage.error:
            consecutive_judge_errors += 1
            print(
                f"Judge 调用失败：{score.system_name.value}:{score.sample_id} "
                f"{score.judge_usage.error}",
                file=sys.stderr,
            )
            if consecutive_judge_errors >= args.judge_max_consecutive_errors:
                print(
                    "连续 Judge 调用失败达到上限，停止评分且不写入部分结果。",
                    file=sys.stderr,
                )
                return 2
        else:
            consecutive_judge_errors = 0
        scores.append(score)
    score_manifest = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "metrics_schema_version": METRICS_VERSION,
        "score_run_id": score_dir.name,
        "scored_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "scoring_rules_version": SCORING_RULES_VERSION,
        "source_run": {
            "run_id": run_manifest.get("run_id"),
            "run_dir": str(run_dir),
            "status": run_manifest.get("status"),
            "manifest_sha256": sha256_file(manifest_path),
            "results_sha256": sha256_file(results_path),
            "result_count": len(results),
            "scored_count": len(scores),
        },
        "gold": {
            "version": gold_info.get("version"),
            "manifest_sha256": current_manifest_sha,
            "dataset_sha256": current_dataset_sha,
            "split": split.value,
        },
        "selection": {
            "sample_ids": sample_ids,
            "systems": systems,
        },
        "judge": {
            "enabled": bool(judge),
            "model": judge_model,
            "prompt_version": JUDGE_PROMPT_VERSION if judge else None,
            "prompt_sha256": judge_prompt_sha256() if judge else None,
            "same_as_system_model": same_model,
            "retry_limit": retry_limit,
            "temperature": JUDGE_TEMPERATURE if judge else None,
            "max_tokens": args.judge_max_tokens,
            "max_consecutive_errors": args.judge_max_consecutive_errors,
            "input_hashes": {
                f"{score.system_name.value}:{score.sample_id}": (
                    score.judge_usage.input_hashes
                )
                for score in scores
                if score.judge_usage.input_hashes
            },
            "reused_calls": sum(
                item["judge_calls"] for item in reused_samples
            ),
            "reused_total_tokens": sum(
                item["judge_total_tokens"] for item in reused_samples
            ),
            "reused_latency_ms": sum(
                item["judge_latency_ms"] for item in reused_samples
            ),
            "reused_samples": reused_samples,
            "reuse_sources": reuse_sources,
        },
        "limitations": [
            "LLM Judge 可选；未启用时纯语义关键点保持 unresolved。",
            "旧 Smoke 多轮顶层计数可能陈旧，评分从 turns/trace 读取。",
            "RAG 结果缺少统一的 token_usage_available，缺失值不伪装为零。",
        ],
    }
    try:
        metrics = write_score_outputs(score_dir, manifest=score_manifest, scores=scores)
    except (OSError, ValueError) as error:
        print(f"写入评分结果失败：{error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "score_run_id": score_dir.name,
                "score_dir": str(score_dir),
                "scored_count": len(scores),
                "needs_review": metrics["overall"]["needs_human_review_count"],
                "strict_task_success_rate": metrics["overall"][
                    "strict_task_success_rate"
                ],
                "judge_enabled": bool(judge),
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
        print(f"评分失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
