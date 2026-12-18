"""统一评估运行框架 CLI。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx

from enterpriseagent.agent.verifier import (
    EVIDENCE_REPAIR_PROMPT_VERSION,
    EVIDENCE_VERIFIER_MAX_REPAIR_ATTEMPTS,
    EVIDENCE_VERIFIER_PROMPT_VERSION,
    EVIDENCE_VERIFIER_TEMPERATURE,
)
from enterpriseagent.config import get_settings
from enterpriseagent.db.client import MySQLClient
from enterpriseagent.evaluation.adapters import RealAdapterFactory
from enterpriseagent.evaluation.dataset import (
    load_gold_selection,
    plan_tasks,
)
from enterpriseagent.evaluation.runner import EvaluationRunner
from enterpriseagent.evaluation.schemas import BASELINE_SYSTEMS, Scope, SystemName
from enterpriseagent.evaluation.storage import (
    RunStorage,
    build_manifest,
    sha256_file,
)
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.schemas.evaluation import DatasetSplit
from enterpriseagent.tools.business import load_user_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_FILES = {
    ChunkStrategy.FIXED_SIZE: PROJECT_ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    ChunkStrategy.MARKDOWN_STRUCTURE: PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_markdown.jsonl",
}
SYSTEMS = [system.value for system in SystemName]
STRATEGIES = {"fixed": ChunkStrategy.FIXED_SIZE, "markdown": ChunkStrategy.MARKDOWN_STRUCTURE}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一运行 Gold 评估")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--systems", default="all")
    parser.add_argument("--scope", choices=("common", "end_to_end"), default="common")
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--strategy", choices=("fixed", "markdown"), default="markdown")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument(
        "--enable-evidence-termination",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用证据增益与检索终止策略（默认读取 ENABLE_EVIDENCE_TERMINATION）",
    )
    parser.add_argument(
        "--enable-evidence-verifier",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用在线 Evidence Verifier（默认读取 ENABLE_EVIDENCE_VERIFIER）",
    )
    parser.add_argument(
        "--enable-planning-optimization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用工具规划优化（默认读取 ENABLE_PLANNING_OPTIMIZATION）",
    )
    parser.add_argument(
        "--enable-context-resolution",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用多轮上下文解析（默认读取 ENABLE_CONTEXT_RESOLUTION）",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit 不能为负数")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k 必须大于 0")
    if args.resume and args.dry_run:
        parser.error("--resume 不能与 --dry-run 同时使用")
    if args.resume and args.output_dir is None:
        parser.error("--resume 需要指定已有 --output-dir")
    return args


def parse_systems(value: str) -> list[SystemName]:
    if value == "all":
        return list(BASELINE_SYSTEMS)
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in names if item not in SYSTEMS]
    if unknown:
        raise ValueError(f"未知系统：{', '.join(unknown)}")
    result: list[SystemName] = []
    for item in names:
        system = SystemName(item)
        if system not in result:
            result.append(system)
    return result


def task_plan_payload(tasks) -> list[dict]:
    return [
        {
            "system_name": task.system_name.value,
            "sample_id": task.sample.sample_id,
            "split": task.sample.split.value,
            "scope": task.scope.value,
            "question_type": task.sample.question_type.value,
            "capability_support": task.capability_support.value,
        }
        for task in tasks
    ]


def build_run_config(
    *,
    split: DatasetSplit,
    scope: Scope,
    systems: list[SystemName],
    sample_ids: list[str] | None,
    limit: int | None,
    seed: int | None,
    strategy: str,
    top_k: int,
    no_reranker: bool,
    adaptive_rag_mode: str,
    enable_evidence_termination: bool,
    enable_evidence_verifier: bool = False,
    verifier_model: str = "",
    enable_planning_optimization: bool = False,
    enable_context_resolution: bool = False,
    project_root: Path,
) -> dict[str, object]:
    config: dict[str, object] = {
        "split": split.value,
        "scope": scope.value,
        "systems": [system.value for system in systems],
        "sample_ids": sample_ids,
        "limit": limit,
        "seed": seed,
        "strategy": strategy,
        "top_k": top_k,
        "no_reranker": no_reranker,
        "gold_manifest_sha256": sha256_file(
            project_root / "data" / "evaluation" / "gold_manifest.json"
        ),
        "gold_dataset_sha256": sha256_file(
            project_root / "data" / "evaluation" / "gold_dataset.json"
        ),
    }
    if SystemName.ADAPTIVE_AGENT in systems:
        config["adaptive_rag_mode"] = adaptive_rag_mode
        config["enable_evidence_termination"] = enable_evidence_termination
        config["enable_evidence_verifier"] = enable_evidence_verifier
        config["verifier_model"] = verifier_model
        config["verifier_prompt_version"] = EVIDENCE_VERIFIER_PROMPT_VERSION
        config["verifier_repair_prompt_version"] = EVIDENCE_REPAIR_PROMPT_VERSION
        config["verifier_temperature"] = EVIDENCE_VERIFIER_TEMPERATURE
        config["verifier_max_repair_attempts"] = EVIDENCE_VERIFIER_MAX_REPAIR_ATTEMPTS
        config["enable_planning_optimization"] = enable_planning_optimization
        config["enable_context_resolution"] = enable_context_resolution
    return config


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    split = DatasetSplit(args.split)
    if split == DatasetSplit.TEST and not args.allow_test:
        print("错误：Test split 需要显式 --allow-test", file=sys.stderr)
        return 2
    scope = Scope(args.scope)
    systems = parse_systems(args.systems)
    sample_ids = (
        [item.strip() for item in args.sample_ids.split(",") if item.strip()]
        if args.sample_ids
        else None
    )
    try:
        selection = load_gold_selection(
            PROJECT_ROOT,
            split=split,
            allow_test=args.allow_test,
        )
        tasks = plan_tasks(
            selection,
            scope=scope,
            systems=systems,
            sample_ids=sample_ids,
            limit=args.limit,
            seed=args.seed,
        )
    except ValueError as error:
        print(f"评估计划失败：{error}", file=sys.stderr)
        return 2

    plan = task_plan_payload(tasks)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "split": split.value,
                    "scope": scope.value,
                    "systems": [system.value for system in systems],
                    "sample_count": len({task.sample.sample_id for task in tasks}),
                    "task_count": len(tasks),
                    "plan": plan,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    settings = get_settings()
    enable_evidence_termination = (
        args.enable_evidence_termination
        if args.enable_evidence_termination is not None
        else settings.enable_evidence_termination
    )
    enable_evidence_verifier = (
        args.enable_evidence_verifier
        if args.enable_evidence_verifier is not None
        else settings.enable_evidence_verifier
    )
    enable_planning_optimization = (
        args.enable_planning_optimization
        if args.enable_planning_optimization is not None
        else settings.enable_planning_optimization
    )
    enable_context_resolution = (
        args.enable_context_resolution
        if args.enable_context_resolution is not None
        else settings.enable_context_resolution
    )
    strategy = STRATEGIES[args.strategy]
    top_k = args.top_k or settings.final_top_k
    run_id = args.run_id or datetime.now(UTC).strftime("eval-%Y%m%dT%H%M%SZ")
    if args.output_dir is None:
        run_dir = PROJECT_ROOT / "data" / "evaluation" / "runs" / run_id
    else:
        run_dir = args.output_dir
    config = build_run_config(
        split=split,
        scope=scope,
        systems=systems,
        sample_ids=sample_ids,
        limit=args.limit,
        seed=args.seed,
        strategy=args.strategy,
        top_k=top_k,
        no_reranker=args.no_reranker,
        adaptive_rag_mode=settings.adaptive_rag_mode,
        enable_evidence_termination=enable_evidence_termination,
        enable_evidence_verifier=enable_evidence_verifier,
        verifier_model=settings.llm_model,
        enable_planning_optimization=enable_planning_optimization,
        enable_context_resolution=enable_context_resolution,
        project_root=PROJECT_ROOT,
    )
    manifest = build_manifest(
        run_id=run_id,
        config=config,
        plan=plan,
        project_root=PROJECT_ROOT,
        settings=settings,
        strategy=strategy.value,
        top_k=top_k,
        no_reranker=args.no_reranker,
        gold_manifest_sha256=config["gold_manifest_sha256"],
        gold_dataset_sha256=config["gold_dataset_sha256"],
        gold_manifest=selection.manifest,
    )
    storage = RunStorage(run_dir)
    try:
        storage.initialize(manifest, resume=args.resume)
    except ValueError as error:
        print(f"运行目录失败：{error}", file=sys.stderr)
        return 2

    with MySQLClient(settings) as db_client, httpx.Client() as http_client:
        llm_client = LLMClient(settings=settings)
        lazy_rag = LazyRAGPipeline(
            settings=settings,
            http_client=http_client,
            llm_client=llm_client,
            chunk_files=CHUNK_FILES,
            top_k=top_k,
            no_reranker=args.no_reranker,
        )
        factory = RealAdapterFactory(
            rag_pipeline=cast(NaiveRAGPipeline, lazy_rag),
            llm_client=llm_client,
            db_client=db_client,
            top_k=top_k,
            strategy=strategy,
            current_date=datetime.now().date(),
            no_reranker=args.no_reranker,
            adaptive_knowledge_mode=settings.adaptive_rag_mode,
            enable_evidence_termination=enable_evidence_termination,
            enable_evidence_verifier=enable_evidence_verifier,
            enable_planning_optimization=enable_planning_optimization,
            enable_context_resolution=enable_context_resolution,
        )
        runner = EvaluationRunner(
            run_id=run_id,
            storage=storage,
            identity_loader=lambda employee_id: load_user_context(
                db_client, employee_id
            ),
            adapter_factory=factory,
            take_init_ms=lazy_rag.take_init_ms,
        )
        summary = runner.run(tasks, resume=args.resume)
    print(summary.model_dump_json(indent=2))
    print(f"运行目录：{run_dir}")
    return 0 if summary.infrastructure_errors == 0 and summary.system_errors == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"评估运行失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
