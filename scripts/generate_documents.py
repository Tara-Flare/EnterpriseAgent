"""企业候选文档批量生成脚本入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.document_generator import generate_documents
from enterpriseagent.schemas.company import DepartmentId

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "candidates"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUT_DIR / "generation_report.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量生成企业候选文档")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--department",
        choices=[department.value for department in DepartmentId],
        help="仅生成指定部门的文档",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="本次最多处理的候选文档数量",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = generate_documents(
        args.config,
        args.catalog,
        args.output_dir,
        department=args.department,
        limit=args.limit,
        report_path=args.report,
    )

    counts = result.counts
    print(
        "生成完成："
        f"新增 {counts['generated']}，"
        f"跳过 {counts['skipped']}，"
        f"失败 {counts['failed']}"
    )
    print(
        "Token 消耗："
        f"prompt={result.prompt_tokens} "
        f"completion={result.completion_tokens} "
        f"total={result.total_tokens}"
    )
    for item in result.items:
        if item.status == "generated":
            print(f"  [新增] {item.document_id} -> {item.path}")
        elif item.status == "skipped":
            print(f"  [跳过] {item.document_id} -> {item.path}")
        else:
            print(f"  [失败] {item.document_id}: {item.error}", file=sys.stderr)

    print(f"报告：{args.report}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
