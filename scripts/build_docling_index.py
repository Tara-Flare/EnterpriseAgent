"""构建 Docling Hybrid Chunk 的 DashScope Embedding 与独立 Qdrant 索引。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from enterpriseagent.config import get_settings
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder
from enterpriseagent.rag.retrieval.qdrant_index import QdrantVectorStore
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建 Docling Hybrid Chunk Embedding 与 Qdrant 索引"
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Docling Chunk JSONL 输入文件，可重复传入多个 --input",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="仅重建目标 Docling Collection（默认 enterprise_chunks_docling_v1）",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="可选 Docling Collection 名称；默认读取 DOCLING_COLLECTION_NAME",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args(argv)


def load_chunks(path: Path) -> list[Chunk]:
    """加载并校验单个 Docling Chunk JSONL 文件。"""

    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunk = Chunk.model_validate_json(line)
            except Exception as error:
                raise ValueError(
                    f"{path}:{line_number} Chunk 校验失败: {error}"
                ) from error
            if chunk.strategy != ChunkStrategy.DOCLING_HYBRID:
                raise ValueError(
                    f"{path}:{line_number} 仅支持 "
                    f"{ChunkStrategy.DOCLING_HYBRID.value} Chunk，"
                    f"实际为 {chunk.strategy.value}"
                )
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"Chunk 文件为空: {path}")
    return chunks


def load_all_chunks(
    paths: Sequence[Path],
) -> tuple[list[Chunk], list[tuple[Path, int]]]:
    """合并全部输入文件，并检查跨文件 Chunk ID 唯一性。"""

    if not paths:
        raise ValueError("至少需要一个 --input 文件")
    all_chunks: list[Chunk] = []
    counts: list[tuple[Path, int]] = []
    seen_ids: dict[str, Path] = {}
    for path in paths:
        chunks = load_chunks(path)
        counts.append((path, len(chunks)))
        for chunk in chunks:
            previous = seen_ids.get(chunk.chunk_id)
            if previous is not None:
                raise ValueError(
                    f"Chunk ID 重复: {chunk.chunk_id}（{previous} 与 {path}）"
                )
            seen_ids[chunk.chunk_id] = path
            all_chunks.append(chunk)
    return all_chunks, counts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chunks, counts = load_all_chunks(args.input)
    settings = get_settings()
    if args.collection:
        collection = args.collection.strip()
        if not collection:
            raise ValueError("--collection 不能为空")
        if hasattr(settings, "model_copy"):
            settings = settings.model_copy(
                update={"docling_collection_name": collection}
            )
        else:
            from types import SimpleNamespace

            data = dict(vars(settings))
            data["docling_collection_name"] = collection
            settings = SimpleNamespace(**data)

    import httpx

    with httpx.Client() as http_client:
        embedder = DashScopeEmbedder.from_settings(http_client, settings)
        store = QdrantVectorStore(settings)
        result = store.build_docling(
            chunks,
            embedder,
            recreate=args.recreate,
            batch_size=args.batch_size,
        )
        for path, count in counts:
            print(
                json.dumps(
                    {
                        "input": str(path),
                        "chunks": count,
                    },
                    ensure_ascii=False,
                )
            )
        print(
            json.dumps(
                {
                    "collection": result.collection_name,
                    "chunks": result.count,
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
