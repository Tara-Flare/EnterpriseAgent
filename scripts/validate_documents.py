"""企业文档数据质量校验脚本入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.quality import (
    QualityIssue,
    load_document_file,
    prepare_validation_documents,
    scan_markdown_files,
    validate_corpus,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_CANDIDATES_DIR = PROJECT_ROOT / "data" / "candidates"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验企业文档数据质量")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES_DIR)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="要求目录中的 25 份文档全部存在",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    company = load_company_config(args.config)
    catalog = load_document_catalog(args.catalog)

    formal_documents = []
    candidate_documents = []
    parse_issues: list[QualityIssue] = []

    for directory, is_candidate in (
        (args.documents_dir, False),
        (args.candidates_dir, True),
    ):
        for path in scan_markdown_files(directory):
            try:
                document = load_document_file(path)
            except (OSError, ValueError) as exc:
                parse_issues.append(
                    QualityIssue(
                        document_id=str(path),
                        code="parse.error",
                        message=str(exc),
                    )
                )
                continue
            if is_candidate:
                candidate_documents.append(document)
            else:
                formal_documents.append(document)

    documents, candidate_ids = prepare_validation_documents(
        formal_documents,
        candidate_documents,
    )
    report = validate_corpus(
        documents,
        catalog,
        company,
        candidate_ids=candidate_ids,
    )
    report.issues.extend(parse_issues)

    if args.require_complete:
        present_ids = {document.metadata.document_id for document in documents}
        for document_id in catalog.by_id:
            if document_id not in present_ids:
                report.issues.append(
                    QualityIssue(
                        document_id=document_id,
                        code="catalog.missing",
                        message="目录规划的文档尚未生成",
                    )
                )

    print(
        f"校验完成：检查 {report.checked} 份文档，"
        f"问题 {len(report.issues)} 个，"
        f"待人工审核 {len(report.pending_review)} 份"
    )
    if report.pending_review:
        print(f"待审核候选文档：{'、'.join(report.pending_review)}")

    for issue in report.issues:
        print(
            f"  [问题] {issue.document_id} {issue.code}: {issue.message}",
            file=sys.stderr,
        )

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
