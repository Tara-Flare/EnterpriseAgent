"""生成 P5.1 多格式企业文档样例（PDF/DOCX/XLSX/扫描版 PDF）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from enterpriseagent.rag.ingestion.sample_builder import (
    DEFAULT_SOURCE_DIR,
    generate_document_samples,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成多格式企业文档样例")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="样例原始文档输出目录",
    )
    parser.add_argument(
        "--font",
        type=Path,
        default=None,
        help="中文字体 TTF/TTC 路径（默认自动查找系统字体）",
    )
    parser.add_argument(
        "--verification-only",
        action="store_true",
        help="仅生成新增的 3 份验证文件，不覆盖已有 4 份样例",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        paths = generate_document_samples(
            args.output_dir,
            font_path=args.font,
            verification_only=args.verification_only,
        )
    except Exception as error:  # noqa: BLE001 - CLI 统一输出错误
        print(f"样例生成失败：{error}")
        return 1
    print("样例生成成功：")
    for label, path in (
        ("文本型 PDF", paths.pdf),
        ("DOCX", paths.docx),
        ("XLSX", paths.xlsx),
        ("扫描版 PDF", paths.scanned_pdf),
        ("合同制度 PDF", paths.contract_pdf),
        ("报销制度 DOCX", paths.reimbursement_docx),
        ("职级制度 XLSX", paths.job_level_xlsx),
        ("说明", paths.readme),
    ):
        print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
