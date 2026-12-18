"""候选文档人工审核批准脚本入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.approval import approve_documents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_CANDIDATES_DIR = PROJECT_ROOT / "data" / "candidates"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_LOG_PATH = PROJECT_ROOT / "data" / "review" / "approval_log.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="根据明确指定的文档编号批准候选文档",
    )
    parser.add_argument("document_ids", nargs="+", help="要批准的文档编号")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES_DIR)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--reviewer", default="manual", help="审核人标识")
    parser.add_argument("--note", default=None, help="审核备注")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = approve_documents(
            args.document_ids,
            config_path=args.config,
            catalog_path=args.catalog,
            candidates_dir=args.candidates_dir,
            documents_dir=args.documents_dir,
            log_path=args.log,
            reviewer=args.reviewer,
            note=args.note,
        )
    except (OSError, ValueError) as exc:
        print(f"批准失败：{exc}", file=sys.stderr)
        return 2

    counts = result.counts
    print(
        f"批准完成：成功 {counts.get('approved', 0)}，"
        f"失败 {counts.get('failed', 0)}"
    )
    for item in result.items:
        if item.status == "approved":
            print(f"  [已批准] {item.document_id} -> {item.target_path}")
        else:
            print(f"  [失败] {item.document_id}: {item.error}", file=sys.stderr)
    print(f"审核记录：{result.log_path}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
