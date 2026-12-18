"""Gold Dataset 冻结校验。"""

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
from enterpriseagent.data_generation.gold_validation import validate_gold_dataset
from enterpriseagent.schemas.catalog import load_document_catalog
from enterpriseagent.schemas.evaluation import EvaluationSample

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = PROJECT_ROOT / "data" / "evaluation" / "gold_dataset.json"
DEFAULT_DEV = PROJECT_ROOT / "data" / "evaluation" / "gold_dev.json"
DEFAULT_TEST = PROJECT_ROOT / "data" / "evaluation" / "gold_test.json"
DEFAULT_CATALOG = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED = PROJECT_ROOT / "data" / "structured"


def _load_split(path: Path) -> list[EvaluationSample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationSample.model_validate(item) for item in payload["samples"]]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验冻结 Gold Dataset")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gold = load_evaluation_dataset(args.gold)
    dev = _load_split(args.dev)
    test = _load_split(args.test)
    catalog = load_document_catalog(args.catalog)
    documents = load_evaluation_documents(args.documents_dir)
    business = load_business_data(args.structured_dir)
    report = validate_gold_dataset(gold, dev, test, catalog, documents, business)
    print(f"Gold 校验：{report.counts}，问题 {len(report.issues)} 个")
    for issue in report.issues:
        print(f"[问题] {issue.code}: {issue.message}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
