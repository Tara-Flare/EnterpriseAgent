"""解析单个多格式文档并导出 Markdown、DoclingDocument JSON 与来源元数据。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.rag.ingestion.docling_parser import (
    DoclingDependencyError,
    DocumentParseError,
    ParseOptions,
    ParseStatus,
    UnsupportedDocumentFormatError,
    export_parsed_document,
    parse_document,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 Docling 解析单个文档")
    parser.add_argument("--input", type=Path, required=True, help="输入文档路径")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="解析产物输出目录",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "off", "force"),
        default="auto",
        help="PDF OCR 模式：auto 按页面文字层自动识别，off 关闭，force 强制整页 OCR",
    )
    parser.add_argument(
        "--ocr-lang",
        default="ch",
        help="RapidOCR 语言代码，多个语言用逗号分隔（默认 ch）",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Docling 推理设备（默认 cpu）",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="CPU 线程数（默认 4）",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="已下载的 Docling 模型目录（对应 DOCLING_ARTIFACTS_PATH）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ocr_lang = tuple(
        item.strip() for item in args.ocr_lang.split(",") if item.strip()
    )
    try:
        options = ParseOptions(
            ocr_mode=args.ocr,
            ocr_lang=ocr_lang,
            device=args.device,
            num_threads=args.num_threads,
            artifacts_dir=args.artifacts_dir,
        )
        result = parse_document(args.input, options)
        artifacts = export_parsed_document(result, args.output_dir)
    except FileNotFoundError as error:
        print(f"解析失败：{error}", file=sys.stderr)
        return 1
    except (
        UnsupportedDocumentFormatError,
        DoclingDependencyError,
        DocumentParseError,
        ValueError,
    ) as error:
        print(f"解析失败：{error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - CLI 统一输出错误
        print(f"解析失败：{error}", file=sys.stderr)
        return 1

    stats = result.stats
    print(f"状态：{result.status.value}")
    print(f"格式：{result.source.format}")
    print(f"原始文件：{result.source.source_path}")
    print(f"标题：{result.source.title or '<未识别>'}")
    print(f"耗时：{result.duration_ms:.1f} ms")
    print(
        "文档元素："
        f"{stats.element_count}（文本 {stats.text_count}，表格 {stats.table_count}，"
        f"图片 {stats.picture_count}，分组 {stats.group_count}）"
    )
    print(f"可获得页数：{stats.page_count if stats.page_count is not None else '不可用'}")
    if result.source.sheet_names:
        print(f"工作表：{', '.join(result.source.sheet_names)}")
    if result.source.format == "pdf":
        print(f"OCR 使用：{'是' if result.ocr_used else '否'}")
    for warning in result.warnings:
        print(f"警告：{warning}")
    print(f"Markdown：{artifacts.markdown_path}")
    print(f"JSON：{artifacts.json_path}")
    print(f"元数据：{artifacts.metadata_path}")
    if result.status == ParseStatus.PARTIAL:
        print("提示：解析为部分成功，请检查警告与输出内容", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
