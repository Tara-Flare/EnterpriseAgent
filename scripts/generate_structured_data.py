"""生成虚拟企业结构化业务数据。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import (
    DEFAULT_SEED,
    generate_business_data,
    save_business_data,
)
from enterpriseagent.data_generation.business_validation import validate_business_data
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "structured"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成虚拟企业结构化业务数据")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    company = load_company_config(args.config)
    dataset = generate_business_data(company, seed=args.seed)
    report = validate_business_data(dataset, company)
    if not report.ok:
        for issue in report.issues:
            print(f"[问题] {issue.record_id} {issue.code}: {issue.message}", file=sys.stderr)
        return 1

    save_business_data(dataset, args.output_dir, seed=args.seed)
    print(f"结构化数据已生成：{report.counts}")
    print(f"输出目录：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
