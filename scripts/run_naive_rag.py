"""Naive RAG CLI：问题 + 角色 -> 检索、上下文、答案与引用。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

from enterpriseagent.config import get_settings
from enterpriseagent.llm import LLMClient
from enterpriseagent.rag.knowledge_sources import (
    parse_docling_chunk_files,
    resolve_retrieval_strategies,
)
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import (
    BM25Retriever,
    load_chunks_from_jsonl,
)
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.hybrid import HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.rag.retrieval.rerank import DashScopeReranker
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_FILES = {
    ChunkStrategy.FIXED_SIZE: PROJECT_ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    ChunkStrategy.MARKDOWN_STRUCTURE: PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_markdown.jsonl",
}
STRATEGY_ALIASES = {
    "fixed": ChunkStrategy.FIXED_SIZE,
    "markdown": ChunkStrategy.MARKDOWN_STRUCTURE,
    "docling": ChunkStrategy.DOCLING_HYBRID,
    "markdown+docling": "markdown+docling",
}


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
    if not chunks:
        raise ValueError(f"Chunk 文件为空：{path}")
    return chunks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行企业知识库 Naive RAG")
    parser.add_argument("question")
    parser.add_argument("--role", choices=[role.value for role in Role], required=True)
    parser.add_argument(
        "--strategy",
        choices=("fixed", "markdown", "docling", "markdown+docling"),
        default=None,
        help="显式策略；省略时读取 KNOWLEDGE_SOURCE（默认 markdown）",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--mode", choices=("naive", "advanced"), default="naive")
    parser.add_argument("--no-reranker", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    with httpx.Client() as http_client:
        embedder = DashScopeEmbedder.from_settings(http_client, settings)
        store = QdrantVectorStore(settings)
        strategy = (
            STRATEGY_ALIASES[args.strategy]
            if args.strategy is not None
            else None
        )
        strategies = resolve_retrieval_strategies(
            strategy,
            default_source=settings.knowledge_source,
        )
        hybrid = None
        if args.mode == "advanced":
            bm25_by_strategy: dict[ChunkStrategy, BM25Retriever] = {}
            for current in strategies:
                if current == ChunkStrategy.DOCLING_HYBRID:
                    chunks = load_chunks_from_jsonl(
                        parse_docling_chunk_files(
                            getattr(settings, "docling_chunk_files", None)
                        ),
                        expected_strategy=ChunkStrategy.DOCLING_HYBRID,
                    )
                else:
                    chunks = load_chunks(CHUNK_FILES[current])
                bm25_by_strategy[current] = BM25Retriever(chunks)
            reranker = (
                None
                if args.no_reranker
                else DashScopeReranker(http_client, settings)
            )
            hybrid = HybridRetriever(
                store=store,
                bm25_by_strategy=bm25_by_strategy,
                settings=settings,
                reranker=reranker,
            )
        pipeline = NaiveRAGPipeline(
            settings=settings,
            embedder=embedder,
            store=store,
            llm_client=LLMClient(settings=settings),
            hybrid_retriever=hybrid,
            top_k=args.top_k,
        )
        result = pipeline.answer(
            args.question,
            Role(args.role),
            strategy=strategy,
            top_k=args.top_k,
            mode=args.mode,
        )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0 if result.status != "error" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Naive RAG 执行失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
