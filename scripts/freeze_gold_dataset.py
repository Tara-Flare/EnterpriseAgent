"""冻结最终 Gold Dataset 并写入清单与批准日志。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import load_evaluation_documents
from enterpriseagent.data_generation.gold_freeze import (
    freeze_gold_dataset,
    sha256_file,
    write_gold_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FINAL = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_final.json"
DEFAULT_CATALOG = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED = PROJECT_ROOT / "data" / "structured"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="冻结最终 Gold Dataset")
    parser.add_argument("--final", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    before = sha256_file(args.final)
    catalog = load_document_catalog(args.catalog)
    documents = load_evaluation_documents(args.documents_dir)
    business = load_business_data(args.structured_dir)
    result = freeze_gold_dataset(
        args.final,
        documents=documents,
        catalog=catalog,
        business=business,
        project_root=PROJECT_ROOT,
    )
    outputs = write_gold_outputs(result, output_dir=args.output_dir)
    after = sha256_file(args.final)
    print(f"Gold 冻结完成：{len(result.gold.samples)} 道，全部 approved")
    print("输出：" + "、".join(str(path) for path in outputs.values()))
    print(f"Final 原文件未变化：{before == after}")
    if before != after:
        print("错误：Final 原文件在冻结期间发生变化", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
