"""构建正式文档的固定长度与 Markdown 结构感知切分。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enterpriseagent.rag.ingestion.chunker import (
    ChunkingConfig,
    chunk_documents,
    chunk_stats,
)
from enterpriseagent.rag.ingestion.loader import load_active_documents
from enterpriseagent.schemas.chunk import ChunkStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建文档切分结果")
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--show-document", default="FIN-001")
    return parser.parse_args(argv)


def _write_jsonl(path: Path, chunks: list[object]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = ChunkingConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    loaded = load_active_documents(args.documents_dir)
    if not loaded.ok:
        for issue in loaded.issues:
            print(f"[问题] {issue.path} {issue.code}: {issue.message}", file=sys.stderr)
        return 1

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "documents": len(loaded.documents),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "skipped_inactive": len(loaded.skipped_inactive),
        "strategies": {},
    }

    strategy_files = {
        ChunkStrategy.FIXED_SIZE: "chunks_fixed.jsonl",
        ChunkStrategy.MARKDOWN_STRUCTURE: "chunks_markdown.jsonl",
    }
    all_chunks = {}
    for strategy, filename in strategy_files.items():
        chunks = chunk_documents(loaded.documents, strategy, config)
        all_chunks[strategy] = chunks
        _write_jsonl(output / filename, chunks)
        stats = chunk_stats(chunks)
        manifest["strategies"][strategy.value] = {
            "file": filename,
            **stats,
        }
        print(f"{strategy.value}: {stats}")
        if args.show_document:
            shown = [
                chunk
                for chunk in chunks
                if chunk.document_id == args.show_document
            ]
            sections = sorted(
                {chunk.section for chunk in shown if chunk.section is not None}
            )
            print(
                f"  {args.show_document}: {len(shown)} chunks, "
                f"sections={sections}"
            )

    (output / "chunks_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"输出目录：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
