"""构建 Fixed/Markdown Chunk 的 DashScope Embedding 与 Qdrant 索引。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enterpriseagent.config import get_settings
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_DIR = PROJECT_ROOT / "data" / "processed"
CHUNK_FILES = {
    ChunkStrategy.FIXED_SIZE: "chunks_fixed.jsonl",
    ChunkStrategy.MARKDOWN_STRUCTURE: "chunks_markdown.jsonl",
}
STRATEGY_ALIASES = {
    "fixed": ChunkStrategy.FIXED_SIZE,
    "markdown": ChunkStrategy.MARKDOWN_STRUCTURE,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 Chunk Embedding 与 Qdrant 索引")
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument(
        "--strategy",
        choices=("fixed", "markdown", "all"),
        default="all",
    )
    parser.add_argument("--recreate", action="store_true", help="仅重建 EnterpriseAgent 的集合")
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args(argv)


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.model_validate_json(line))
            except Exception as error:
                raise ValueError(f"{path}:{line_number} Chunk 校验失败: {error}") from error
    if not chunks:
        raise ValueError(f"Chunk 文件为空: {path}")
    return chunks


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    strategies = (
        list(ChunkStrategy)
        if args.strategy == "all"
        else [STRATEGY_ALIASES[args.strategy]]
    )

    import httpx

    with httpx.Client() as http_client:
        embedder = DashScopeEmbedder.from_settings(http_client, settings)
        store = QdrantVectorStore(settings)
        for strategy in strategies:
            path = args.chunks_dir / CHUNK_FILES[strategy]
            chunks = load_chunks(path)
            max_bytes = max(len(chunk.content.encode("utf-8")) for chunk in chunks)
            result = store.build(
                chunks,
                strategy,
                embedder,
                recreate=args.recreate,
                batch_size=args.batch_size,
            )
            print(
                json.dumps(
                    {
                        "strategy": strategy.value,
                        "source": str(path),
                        "chunks": len(chunks),
                        "max_utf8_bytes": max_bytes,
                        "collection": result.collection_name,
                        "indexed_count": result.count,
                        "reused": result.reused,
                        "embedding_model": result.embedding_model,
                        "dimension": settings.embedding_dimension,
                    },
                    ensure_ascii=False,
                )
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"索引构建失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
