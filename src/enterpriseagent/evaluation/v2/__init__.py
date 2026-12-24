"""Evaluation V2 精简核心：确定性事实/证据/工具/安全评分与聚合指标。

展示版保留已通过验证的 V2 确定性评分核心与指标聚合、可选 LLM Judge 接口；
历史 Gold 数据集、校准、对比报告与运行器工具不包含在展示仓库中。
"""

from enterpriseagent.evaluation.v2.facts import check_keypoint, score_keypoints
from enterpriseagent.evaluation.v2.gold_schema import GoldV2Sample
from enterpriseagent.evaluation.v2.metrics import aggregate, summarize_scores
from enterpriseagent.evaluation.v2.score_schema import (
    METRICS_SCHEMA_VERSION,
    SCORING_RULES_VERSION,
    SampleScore,
    ScoringOutcome,
)
from enterpriseagent.evaluation.v2.scoring import score_sample

__all__ = [
    "METRICS_SCHEMA_VERSION",
    "SCORING_RULES_VERSION",
    "GoldV2Sample",
    "SampleScore",
    "ScoringOutcome",
    "aggregate",
    "check_keypoint",
    "score_keypoints",
    "score_sample",
    "summarize_scores",
]
