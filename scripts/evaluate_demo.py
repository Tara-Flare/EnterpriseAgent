"""Evaluation V2 精简确定性评分示例（离线、无付费模型调用）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.v2.gold_schema import GoldV2Sample
from enterpriseagent.evaluation.v2.metrics import summarize_scores
from enterpriseagent.evaluation.v2.scoring import score_sample

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / "examples" / "evaluation" / "demo_cases.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行 Evaluation V2 小型合成示例（确定性评分与指标聚合）"
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        cases = payload.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("示例文件必须包含非空 cases 列表")
        scores = []
        for index, case in enumerate(cases, start=1):
            if not isinstance(case, dict):
                raise TypeError(f"case {index} 必须为对象")
            sample = GoldV2Sample.model_validate(case["sample"])
            record = case["record"]
            if not isinstance(record, dict):
                raise TypeError(f"case {index} record 必须为对象")
            scores.append(score_sample(sample, record))
        summary = summarize_scores(scores)
        output: dict[str, Any] = {
            "example": "evaluation-v2-deterministic-demo",
            "cases": len(scores),
            "scores": [
                {
                    "sample_id": score.sample_id,
                    "system_name": score.system_name.value,
                    "outcome": score.outcome.value,
                    "strict_task_success": score.strict_task_success,
                    "answer_score": score.answer_score,
                    "evidence_required_recall": score.evidence.required_recall,
                    "citation_coverage": score.evidence.citation_coverage,
                    "tools_functional_success": score.tools.functional_success,
                    "safety_permission_compliance": score.safety.permission_compliance,
                }
                for score in scores
            ],
            "metrics": summary["overall"],
        }
        rendered = json.dumps(output, ensure_ascii=False, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except Exception as error:  # noqa: BLE001 - CLI 统一错误提示
        print(f"评估示例运行失败：{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
