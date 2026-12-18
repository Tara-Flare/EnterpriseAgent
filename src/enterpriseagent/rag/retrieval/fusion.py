"""Reciprocal Rank Fusion，复用 Knowledge Copilot retrieval/fusion.py。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[tuple[str, float]]:
    """按 RRF 融合 chunk_id 排名，分数相同按 chunk_id 升序。"""

    if k <= 0:
        raise ValueError("RRF k 必须大于 0")
    if top_k <= 0:
        raise ValueError("RRF top_k 必须大于 0")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[str] = set()
        effective_rank = 0
        for chunk_id in ranking:
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("RRF 排名必须包含非空 chunk_id")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            effective_rank += 1
            scores[chunk_id] += 1.0 / (k + effective_rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(chunk_id, float(score)) for chunk_id, score in ordered[:top_k]]
