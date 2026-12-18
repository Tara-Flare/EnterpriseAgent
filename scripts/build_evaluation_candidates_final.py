"""以 ChatGPT V3 为基础生成最终候选评估集与复核材料。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enterpriseagent.data_generation.business_data import load_business_data
from enterpriseagent.data_generation.evaluation import (
    load_evaluation_dataset,
    load_evaluation_documents,
)
from enterpriseagent.data_generation.evaluation_final import (
    build_final_v3,
    sha256_file,
    write_final_outputs,
)
from enterpriseagent.schemas.catalog import load_document_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V1 = PROJECT_ROOT / "data" / "evaluation" / "evaluation_samples.json"
DEFAULT_V2 = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v2.json"
DEFAULT_V3_CODEX = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v3.json"
DEFAULT_V3_CHATGPT = PROJECT_ROOT / "data" / "evaluation" / "evaluation_candidates_v3_chatgpt.json"
DEFAULT_CATALOG = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DEFAULT_DOCUMENTS = PROJECT_ROOT / "data" / "documents"
DEFAULT_STRUCTURED = PROJECT_ROOT / "data" / "structured"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "review"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建最终候选评估集")
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1)
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2)
    parser.add_argument("--v3-codex", type=Path, default=DEFAULT_V3_CODEX)
    parser.add_argument("--v3-chatgpt", type=Path, default=DEFAULT_V3_CHATGPT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--structured-dir", type=Path, default=DEFAULT_STRUCTURED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tracked = [args.v1, args.v2, args.v3_codex, args.v3_chatgpt]
    before = {path: sha256_file(path) for path in tracked}
    catalog = load_document_catalog(args.catalog)
    documents = load_evaluation_documents(args.documents_dir)
    business = load_business_data(args.structured_dir)
    chatgpt = load_evaluation_dataset(args.v3_chatgpt)
    codex = load_evaluation_dataset(args.v3_codex)
    result = build_final_v3(chatgpt, codex, documents, catalog, business)
    outputs = write_final_outputs(
        result,
        v1_path=args.v1,
        v2_path=args.v2,
        codex_path=args.v3_codex,
        chatgpt_path=args.v3_chatgpt,
        output_dir=args.output_dir,
    )
    after = {path: sha256_file(path) for path in tracked}
    print(f"最终候选集：{len(result.dataset.samples)} 道")
    print(f"校验问题：{result.audit_summary['validation_issue_count']}")
    print(f"原始文件未变化：{before == after}")
    print("输出：" + "、".join(str(path) for path in outputs.values()))
    if before != after:
        print("错误：受保护的原始文件发生变化", file=sys.stderr)
        return 2
    if result.audit_summary["validation_issue_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
