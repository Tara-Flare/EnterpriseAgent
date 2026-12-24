"""从 P5.1 DoclingDocument JSON 构建 P5.2 结构感知 Chunk JSONL。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.rag.ingestion.docling_chunker import (
    DEFAULT_METADATA_MANIFEST,
    DEFAULT_TOKENIZER_MODEL,
    DoclingChunkingConfig,
    DoclingChunkingError,
    chunk_parsed_document,
    write_chunks_jsonl,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 Docling HybridChunker 从已解析 JSON 构建 Chunk JSONL"
    )
    parser.add_argument("--input", type=Path, required=True, help="DoclingDocument JSON")
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="P5.1 解析元数据 JSON（默认 <input-stem>.meta.json）",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_METADATA_MANIFEST,
        help="可信业务元数据 Manifest",
    )
    parser.add_argument("--output", type=Path, required=True, help="输出 Chunk JSONL")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Contextualized Text 最大 Token 数（默认 512）",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=DEFAULT_TOKENIZER_MODEL,
        help=f"Tokenizer 模型或本地目录（默认 {DEFAULT_TOKENIZER_MODEL}）",
    )
    parser.add_argument(
        "--tokenizer-artifacts-dir",
        type=Path,
        default=None,
        help="预下载 Tokenizer 目录（可选）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = DoclingChunkingConfig(
            max_tokens=args.max_tokens,
            tokenizer_model=args.tokenizer_model,
            tokenizer_artifacts_dir=args.tokenizer_artifacts_dir,
        )
        result = chunk_parsed_document(
            args.input,
            args.manifest,
            meta_path=args.meta,
            config=config,
        )
        output, stats_path = write_chunks_jsonl(result, args.output)
    except (DoclingChunkingError, FileNotFoundError, ValueError) as error:
        print(f"切分失败：{error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - CLI 统一输出错误
        print(f"切分失败：{error}", file=sys.stderr)
        return 1

    stats = result.stats
    metadata = result.business.metadata
    print("状态：success")
    print(f"物理来源：{result.business.source_path} ({result.business.source_format})")
    print(
        f"业务文档：{metadata.document_id} v{metadata.version} "
        f"{metadata.title} status={metadata.status.value}"
    )
    print(
        "访问权限："
        + ", ".join(role.value for role in metadata.allowed_roles)
    )
    print(f"物理身份：{result.business.source_file_id}")
    print(
        "Tokenizer："
        f"{result.tokenizer.model_name} ({result.tokenizer.tokenizer_class}, "
        f"transformers {result.tokenizer.library_version}, "
        f"approximation={result.tokenizer.approximation})"
    )
    print(f"Token Budget：{config.max_tokens}")
    print(f"耗时：{result.duration_ms:.1f} ms")
    print(
        "Chunk 统计："
        f"count={stats.chunk_count}, "
        f"ctx_tokens[min/avg/max]="
        f"{stats.min_token_count}/{stats.avg_token_count}/{stats.max_token_count}, "
        f"raw_tokens[min/avg/max]="
        f"{stats.raw_min_token_count}/{stats.raw_avg_token_count}/{stats.raw_max_token_count}, "
        f"table_chunks={stats.table_chunk_count}, "
        f"context_enhanced={stats.context_enhanced_chunk_count}, "
        f"oversized={stats.oversized_count}"
    )
    for warning in result.warnings:
        print(f"警告：{warning}")
    print(f"Chunk JSONL：{output}")
    print(f"统计 JSON：{stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
