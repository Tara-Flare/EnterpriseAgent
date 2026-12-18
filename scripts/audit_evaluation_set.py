"""只读审查候选评估集，生成逐题问题清单与质量报告。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.evaluation_audit import (
    audit_evaluation_dataset,
    sha256_file,
    write_audit_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED_DIR = PROJECT_ROOT / "data" / "structured"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "review"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="只读审查候选评估集")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED_DIR)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION_PATH)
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
    report = audit_evaluation_dataset(
        dataset,
        catalog,
        documents,
        business,
        company,
        source_sha256=before,
        output_sha256=before,
    )
    after = sha256_file(args.evaluation)
    # 重新绑定审查后哈希，确保汇总报告可核对原始文件未被修改。
    report.output_sha256 = after
    outputs = write_audit_outputs(report, args.output_dir)
    summary = report.summary()
    print(
        f"审查完成：{summary['coverage']['audited']} 道，"
        f"有问题 {summary['coverage']['with_issues']} 道，"
        f"原始 SHA256 未变化={summary['source']['unchanged']}"
    )
    print("建议分布：" + str(summary["review_recommendation_counts"]))
    print("输出：" + "、".join(str(path) for path in outputs.values()))
    if not summary["source"]["unchanged"]:
        print("错误：原始评估集在审查期间发生变化", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
