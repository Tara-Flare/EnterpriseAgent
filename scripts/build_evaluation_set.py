"""构建候选评估样本集。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    build_evaluation_dataset,
    load_evaluation_documents,
    save_evaluation_dataset,
)
from enterpriseagent.data_generation.evaluation_validation import (
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED_DIR = PROJECT_ROOT / "data" / "structured"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建候选评估样本集")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    company = load_company_config(args.config)
    catalog = load_document_catalog(args.catalog)
    business = load_business_data(args.structured_dir)
    documents = load_evaluation_documents(args.documents_dir)
    dataset = build_evaluation_dataset(catalog, documents, business, company)
    report = validate_evaluation_dataset(dataset, catalog, documents, business)
    if not report.ok:
        for issue in report.issues:
            print(f"[问题] {issue.sample_id} {issue.code}: {issue.message}", file=sys.stderr)
        return 1

    save_evaluation_dataset(dataset, args.output_dir)
    print(f"评估样本已生成：{report.counts}")
    print(f"输出目录：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
