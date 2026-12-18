"""构建独立审核后的候选评估集 V3。"""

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
from enterpriseagent.data_generation.evaluation_v3 import (
    build_candidate_v3,
    sha256_file,
    write_v3_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V1_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
DEFAULT_V2_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v2.json"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED_DIR = PROJECT_ROOT / "data" / "structured"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "review"
DEFAULT_V2_AUDIT_PATH = DEFAULT_OUTPUT_DIR / "audit_results.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建候选评估集 V3 与人工复核材料")
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1_PATH)
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2_PATH)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    v1_before = sha256_file(args.v1)
    v2_before = sha256_file(args.v2)
    catalog = load_document_catalog(args.catalog)
    documents = load_evaluation_documents(args.documents_dir)
    business = load_business_data(args.structured_dir)
    v2 = load_evaluation_dataset(args.v2)
    v2_audit_rows = []
    if DEFAULT_V2_AUDIT_PATH.exists():
        v2_audit_rows = [
            json.loads(line)
            for line in DEFAULT_V2_AUDIT_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    result = build_candidate_v3(
        v2,
        documents,
        catalog,
        business,
        v2_audit_rows,
    )
    outputs = write_v3_outputs(
        result,
        v1_path=args.v1,
        v2_path=args.v2,
        output_dir=args.output_dir,
    )
    v1_after = sha256_file(args.v1)
    v2_after = sha256_file(args.v2)
    print(f"V3 构建完成：{len(result.dataset.samples)} 道")
    print(
        "保留/修订："
        f"{sum(1 for row in result.independent_review if row['decision'] == 'keep')}/"
        f"{sum(1 for row in result.independent_review if row['decision'] == 'revise')}"
    )
    print(f"V1/V2 原始 SHA256 未变化：{v1_before == v1_after and v2_before == v2_after}")
    print("输出：" + "、".join(str(path) for path in outputs.values()))
    if v1_before != v1_after or v2_before != v2_after:
        print("错误：V1 或 V2 在构建期间发生变化", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
