"""Dense Retrieval CLI：问题 + 角色 -> Qdrant Top-K Chunk。"""

from __future__ import annotations

import argparse
import json
import sys

import httpx

from enterpriseagent.config import get_settings
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.schemas.chunk import ChunkStrategy
from enterpriseagent.schemas.company import Role

STRATEGY_ALIASES = {
    "fixed": ChunkStrategy.FIXED_SIZE,
    "markdown": ChunkStrategy.MARKDOWN_STRUCTURE,
    "docling": ChunkStrategy.DOCLING_HYBRID,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dense Retrieval 查询 Chunk")
    parser.add_argument("question")
    parser.add_argument("--role", choices=[role.value for role in Role], required=True)
    parser.add_argument(
        "--strategy",
        choices=("fixed", "markdown", "docling"),
        default="markdown",
    )
    parser.add_argument("--top-k", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    strategy = STRATEGY_ALIASES[args.strategy]
    role = Role(args.role)
    with httpx.Client() as http_client:
        embedder = DashScopeEmbedder.from_settings(http_client, settings)
        query = embedder.encode([args.question], "query")
        store = QdrantVectorStore(settings)
        hits = store.search(strategy, query.matrix[0], role, top_k=args.top_k)

    payload = {
        "question": args.question,
        "role": role.value,
        "strategy": strategy.value,
        "query_tokens": query.tokens,
        "query_latency_ms": round(query.latency_ms, 2),
        "hits": [
            {
                **hit.chunk.model_dump(mode="json"),
                "rank": rank,
                "score": round(hit.score, 6),
            }
            for rank, hit in enumerate(hits, start=1)
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"检索失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
