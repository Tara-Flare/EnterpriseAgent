"""构建候选评估集 V2，并生成人工复核材料。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.evaluation_revision import (
    build_candidate_v2,
    sha256_file,
    write_revision_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED_DIR = PROJECT_ROOT / "data" / "structured"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "data" / "evaluation" / "review" / "audit_results.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "review"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建候选评估集 V2 与人工复核材料")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED_DIR)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION_PATH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    before = sha256_file(args.evaluation)
    company = load_company_config(args.config)
    catalog = load_document_catalog(args.catalog)
    business = load_business_data(args.structured_dir)
    documents = load_evaluation_documents(args.documents_dir)
    dataset = load_evaluation_dataset(args.evaluation)
    original_audit_rows = [
        json.loads(line)
        for line in args.audit.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = build_candidate_v2(
        dataset,
        catalog,
        documents,
        business,
        company,
        original_audit_rows,
    )
    outputs = write_revision_outputs(
        result,
        original_path=args.evaluation,
        output_dir=args.output_dir,
    )
    after = sha256_file(args.evaluation)
    summary = result.corrected_summary
    print(
        f"V2 构建完成：{len(result.dataset.samples)} 道，"
        f"原始 SHA256 未变化={before == after}"
    )
    print(
        "修订/保留："
        f"{sum(1 for row in result.revision_entries if row['action'] == 'revise')}/"
        f"{sum(1 for row in result.revision_entries if row['action'] == 'keep')}"
    )
    print("V2 修正后建议：" + str(summary["v2"]["recommendation_counts"]))
    print("输出：" + "、".join(str(path) for path in outputs.values()))
    if before != after:
        print("错误：原始评估集在修订期间发生变化", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
