"""LangGraph 单轮 / Agentic 企业 Agent CLI。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import cast

import httpx

from enterpriseagent.agent import (
    AdaptiveChatSession,
    AgentDependencies,
    ChatSession,
    run_adaptive,
    run_agent,
    run_agentic,
)
from enterpriseagent.config import get_settings
from enterpriseagent.db.client import MySQLClient
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.knowledge_sources import parse_docling_chunk_files
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.schemas.agent import AgentResult
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.tools.business import BusinessToolError, load_user_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_FILES = {
    ChunkStrategy.FIXED_SIZE: PROJECT_ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    ChunkStrategy.MARKDOWN_STRUCTURE: PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_markdown.jsonl",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行企业 Agent")
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--employee-id", required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("single", "agentic", "adaptive"),
        default="single",
    )
    parser.add_argument(
        "--adaptive-rag-mode",
        choices=("naive", "advanced"),
        default=None,
        help="Adaptive 模式纯知识快速路径的检索模式（默认读取 ADAPTIVE_RAG_MODE）",
    )
    parser.add_argument(
        "--knowledge-source",
        choices=("markdown", "docling", "markdown+docling"),
        default=None,
        help="知识来源（默认读取 KNOWLEDGE_SOURCE）",
    )
    parser.add_argument(
        "--enable-evidence-termination",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用证据增益与检索终止策略（原始 agentic 模式不启用）",
    )
    parser.add_argument(
        "--enable-evidence-verifier",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adaptive 优化模式启用在线 Evidence Verifier（原始 agentic 模式不启用）",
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
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="进入进程内多轮会话（Agentic 模式）",
    )
    args = parser.parse_args(argv)
    if args.question is None and not args.interactive:
        parser.error("需要提供问题，或使用 --interactive")
    return args


def print_result(result: AgentResult) -> None:
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


def attach_init_stats(
    result: AgentResult,
    lazy_rag: LazyRAGPipeline,
) -> AgentResult:
    init_ms = lazy_rag.take_init_ms()
    if init_ms <= 0:
        return result
    return result.model_copy(
        update={
            "cold_start": True,
            "latencies_ms": {
                **result.latencies_ms,
                "knowledge_component_init_ms": round(init_ms, 3),
            },
        }
    )


def run_once(
    question: str,
    *,
    mode: str,
    deps: AgentDependencies,
    lazy_rag: LazyRAGPipeline,
    adaptive_knowledge_mode: str = "naive",
    enable_evidence_termination: bool = False,
    enable_evidence_verifier: bool = False,
    enable_planning_optimization: bool = False,
    enable_context_resolution: bool = False,
) -> AgentResult:
    if mode == "agentic":
        result = run_agentic(question, deps)
    elif mode == "adaptive":
        extra_kwargs: dict[str, bool] = {}
        if enable_planning_optimization:
            extra_kwargs["enable_planning_optimization"] = True
        if enable_context_resolution:
            extra_kwargs["enable_context_resolution"] = True
        result = run_adaptive(
            question,
            deps,
            knowledge_mode=adaptive_knowledge_mode,
            enable_evidence_termination=enable_evidence_termination,
            enable_evidence_verifier=enable_evidence_verifier,
            **extra_kwargs,
        )
    else:
        result = run_agent(question, deps)
    return attach_init_stats(result, lazy_rag)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    if args.knowledge_source:
        settings = settings.model_copy(
            update={"knowledge_source": args.knowledge_source}
        )
    with MySQLClient(settings) as db_client:
        try:
            user = load_user_context(db_client, args.employee_id)
        except BusinessToolError as error:
            print(f"身份加载失败：{error}", file=sys.stderr)
            return 1

        with httpx.Client() as http_client:
            llm_client = LLMClient(settings=settings)
            lazy_rag = LazyRAGPipeline(
                settings=settings,
                http_client=http_client,
                llm_client=llm_client,
                chunk_files=CHUNK_FILES,
                docling_chunk_files=parse_docling_chunk_files(
                    getattr(settings, "docling_chunk_files", None)
                ),
                top_k=args.top_k,
                no_reranker=args.no_reranker,
            )
            deps = AgentDependencies(
                llm_client=llm_client,
                rag_pipeline=cast(NaiveRAGPipeline, lazy_rag),
                db_client=db_client,
                user_context=user,
                top_k=args.top_k or settings.final_top_k,
            )
            adaptive_knowledge_mode = (
                args.adaptive_rag_mode or settings.adaptive_rag_mode
            )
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
            if args.interactive:
                session = (
                    AdaptiveChatSession(
                        deps,
                        knowledge_mode=adaptive_knowledge_mode,
                        enable_evidence_termination=enable_evidence_termination,
                        enable_evidence_verifier=enable_evidence_verifier,
                        enable_planning_optimization=enable_planning_optimization,
                        enable_context_resolution=enable_context_resolution,
                    )
                    if args.mode == "adaptive"
                    else ChatSession(deps)
                )
                while True:
                    try:
                        question = input("问题（exit 退出）> ").strip()
                    except EOFError:
                        break
                    if question.lower() in {"exit", "quit"}:
                        break
                    if not question:
                        continue
                    result = attach_init_stats(session.ask(question), lazy_rag)
                    print_result(result)
                    if result.status.value in {"error", "budget_exhausted"}:
                        continue
                return 0

            assert args.question is not None
            result = run_once(
                args.question,
                mode=args.mode,
                deps=deps,
                lazy_rag=lazy_rag,
                adaptive_knowledge_mode=adaptive_knowledge_mode,
                enable_evidence_termination=enable_evidence_termination,
                enable_evidence_verifier=enable_evidence_verifier,
                enable_planning_optimization=enable_planning_optimization,
                enable_context_resolution=enable_context_resolution,
            )
            print_result(result)
            return 0 if result.status.value not in {"error", "budget_exhausted"} else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Agent 执行失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
