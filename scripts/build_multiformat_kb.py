"""多格式知识库统一构建 CLI：解析、切分、隔离索引分阶段执行。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enterpriseagent.rag.ingestion.docling_chunker import (
    DEFAULT_TOKENIZER_MODEL,
    DoclingChunkingConfig,
)
from enterpriseagent.rag.ingestion.docling_parser import ParseOptions
from enterpriseagent.rag.ingestion.multiformat_builder import (
    DEFAULT_BUILD_COLLECTION_NAME,
    DEFAULT_WORK_DIR,
    MULTIFORMAT_SOURCE_FILES,
    MultiFormatBuildError,
    build_multiformat_chunks,
    build_multiformat_index,
    parse_multiformat_sources,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "从 Git 跟踪的 6 份原始样例文件构建多格式知识库；"
            "支持 parse/chunk/index 分阶段执行，不删除或覆盖现有 Collection"
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "parse", "chunk", "index"),
        default="all",
        help="执行阶段：all（默认）、parse、chunk 或 index",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="独立产物目录（默认 data/document_samples/generated，已 Git 忽略）",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="可信业务元数据 Manifest（默认项目内 metadata_manifest.json）",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_BUILD_COLLECTION_NAME,
        help=f"隔离的 Docling Collection 名称（默认 {DEFAULT_BUILD_COLLECTION_NAME}）",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--ocr",
        choices=("auto", "off", "force"),
        default="auto",
        help="PDF OCR 模式（默认 auto）",
    )
    parser.add_argument("--ocr-lang", default="ch", help="RapidOCR 语言代码（默认 ch）")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Docling 推理设备（默认 cpu）",
    )
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tokenizer-model", default=DEFAULT_TOKENIZER_MODEL)
    parser.add_argument("--tokenizer-artifacts-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        work_dir = Path(args.work_dir)
        stages = (
            ("parse", "chunk", "index")
            if args.stage == "all"
            else (args.stage,)
        )
        summary: dict[str, object] = {
            "work_dir": str(work_dir),
            "source_files": list(MULTIFORMAT_SOURCE_FILES),
            "stages": {},
        }
        stages_output = summary["stages"]
        assert isinstance(stages_output, dict)
        if "parse" in stages:
            parse_options = ParseOptions(
                ocr_mode=args.ocr,
                ocr_lang=tuple(
                    item.strip()
                    for item in args.ocr_lang.split(",")
                    if item.strip()
                ),
                device=args.device,
                num_threads=args.num_threads,
                artifacts_dir=args.artifacts_dir,
            )
            parsed = parse_multiformat_sources(
                work_dir=work_dir,
                options=parse_options,
            )
            stages_output["parse"] = [item.to_dict() for item in parsed]
        if "chunk" in stages:
            chunk_config = DoclingChunkingConfig(
                max_tokens=args.max_tokens,
                tokenizer_model=args.tokenizer_model,
                tokenizer_artifacts_dir=args.tokenizer_artifacts_dir,
            )
            chunks = build_multiformat_chunks(
                work_dir=work_dir,
                manifest_path=args.manifest,
                config=chunk_config,
            )
            stages_output["chunk"] = [item.to_dict() for item in chunks]
        if "index" in stages:
            indexed = build_multiformat_index(
                work_dir=work_dir,
                collection_name=args.collection,
                batch_size=args.batch_size,
            )
            stages_output["index"] = indexed.to_dict()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except MultiFormatBuildError as error:
        print(f"多格式知识库构建失败：{error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - CLI 统一输出安全错误
        print(
            f"多格式知识库构建失败：{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
