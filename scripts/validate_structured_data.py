"""校验虚拟企业结构化业务数据。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.business_validation import validate_business_data
from enterpriseagent.schemas.company import load_company_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "structured"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验结构化业务数据")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    company = load_company_config(args.config)
    dataset = load_business_data(args.input_dir)
    report = validate_business_data(dataset, company)
    print(f"业务数据校验：{report.counts}，问题 {len(report.issues)} 个")
    for issue in report.issues:
        print(f"[问题] {issue.record_id} {issue.code}: {issue.message}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
