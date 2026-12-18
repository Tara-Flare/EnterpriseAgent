"""企业基础文档生成脚本入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.seed import (
    GenerationSummary,
    SeedGenerationError,
    generate_seed_documents,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "documents"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成星辰科技企业基础制度文档")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="企业配置 YAML 路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="文档输出目录",
    )
    return parser.parse_args(argv)


def print_summary(summary: GenerationSummary) -> None:
    counts = summary.counts
    print(
        "生成完成："
        f"新增 {counts['generated']}，"
        f"跳过 {counts['skipped']}，"
        f"冲突 {counts['conflicts']}，"
        f"失败 {counts['failed']}"
    )
    for path in summary.generated:
        print(f"  [新增] {path}")
    for path in summary.skipped:
        print(f"  [跳过] {path}")
    for path in summary.conflicts:
        print(f"  [冲突] {path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = generate_seed_documents(args.config, args.output_dir)
    except SeedGenerationError as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        if exc.summary.conflicts:
            for path in exc.summary.conflicts:
                print(f"  [冲突] 文件已存在且内容不同，未覆盖：{path}", file=sys.stderr)
        for path, message in exc.summary.failures:
            print(f"  [失败] {path}：{message}", file=sys.stderr)
        print_summary(exc.summary)
        return 1

    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
