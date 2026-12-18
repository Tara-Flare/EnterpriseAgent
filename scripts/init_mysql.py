"""初始化 enterpriseagent MySQL 数据的 CLI 入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterpriseagent.config import get_settings
from enterpriseagent.db.init import init_database

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = PROJECT_ROOT / "sql" / "schema.sql"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "structured"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="初始化 enterpriseagent MySQL 数据")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = init_database(
        get_settings(),
        schema_path=args.schema,
        data_dir=args.data_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
