"""Dense + 中文 BM25 + RRF + qwen3-rerank 混合检索。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from enterpriseagent.config import Settings
from enterpriseagent.rag.retrieval.bm25 import (
    BM25Hit,
    BM25Retriever,
    build_document_text,
)
from enterpriseagent.rag.retrieval.fusion import reciprocal_rank_fusion
from enterpriseagent.rag.retrieval.qdrant_index import DenseHit, QdrantVectorStore
from enterpriseagent.rag.retrieval.rerank import DashScopeReranker
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus


@dataclass
class HybridResult:
    hits: list[DenseHit]
    dense_hits: list[DenseHit]
    bm25_hits: list[BM25Hit]
    rrf_hits: list[tuple[str, float]]
    rerank_status: str
    rerank_used: bool
    rerank_error: str | None
    rerank_token_usage: dict[str, int] | None
    rerank_attempts: int
    latencies_ms: dict[str, float] = field(default_factory=dict)
    candidate_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "hits": [
                {"chunk_id": hit.chunk.chunk_id, "score": hit.score, "rank": rank}
                for rank, hit in enumerate(self.hits, start=1)
            ],
            "dense_hits": [
                {"chunk_id": hit.chunk.chunk_id, "score": hit.score, "rank": rank}
                for rank, hit in enumerate(self.dense_hits, start=1)
            ],
            "bm25_hits": [
                {"chunk_id": hit.chunk.chunk_id, "score": hit.score, "rank": rank}
                for rank, hit in enumerate(self.bm25_hits, start=1)
            ],
            "rrf_hits": [
                {"chunk_id": chunk_id, "score": score, "rank": rank}
                for rank, (chunk_id, score) in enumerate(self.rrf_hits, start=1)
            ],
            "rerank_status": self.rerank_status,
            "rerank_used": self.rerank_used,
            "rerank_error": self.rerank_error,
            "rerank_token_usage": self.rerank_token_usage,
            "rerank_attempts": self.rerank_attempts,
            "latencies_ms": self.latencies_ms,
            "candidate_counts": self.candidate_counts,
        }


class HybridRetriever:
    def __init__(
        self,
        *,
        store: QdrantVectorStore,
        bm25_by_strategy: dict[ChunkStrategy, BM25Retriever],
        settings: Settings,
        reranker: DashScopeReranker | None = None,
    ) -> None:
        self.store = store
        self.bm25_by_strategy = bm25_by_strategy
        self.settings = settings
        self.reranker = reranker

    def search(
        self,
        question: str,
        query_vector: np.ndarray,
        role: Role | str,
        strategy: ChunkStrategy | str,
        *,
        final_top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> HybridResult:
        if not question.strip():
            raise ValueError("问题不能为空")
        user_role = Role(role)
        chunk_strategy = ChunkStrategy(strategy)
        bm25 = self.bm25_by_strategy.get(chunk_strategy)
        if bm25 is None:
            raise ValueError(f"缺少 {chunk_strategy.value} 的 BM25 索引")
        final_k = final_top_k if final_top_k is not None else self.settings.final_top_k
        if final_k < 1 or final_k > self.settings.fused_top_k:
            raise ValueError("final_top_k 必须在 1 到 fused_top_k 之间")
        reranker_enabled = (
            self.settings.use_reranker if use_reranker is None else use_reranker
        )

        latencies: dict[str, float] = {}
        started = time.perf_counter()
        dense_started = time.perf_counter()
        dense_hits = self.store.search(
            chunk_strategy,
            query_vector,
            user_role,
            top_k=self.settings.dense_top_k,
        )
        latencies["dense_ms"] = round(
            1000 * (time.perf_counter() - dense_started), 3
        )

        bm25_started = time.perf_counter()
        bm25_hits = bm25.search(question, user_role, top_k=self.settings.bm25_top_k)
        latencies["bm25_ms"] = round(
            1000 * (time.perf_counter() - bm25_started), 3
        )

        fusion_started = time.perf_counter()
        rrf_hits = reciprocal_rank_fusion(
            [
                [hit.chunk.chunk_id for hit in dense_hits],
                [hit.chunk.chunk_id for hit in bm25_hits],
            ],
            k=self.settings.rrf_k,
            top_k=self.settings.fused_top_k,
        )
        latencies["fusion_ms"] = round(
            1000 * (time.perf_counter() - fusion_started), 3
        )

        chunk_map: dict[str, Chunk] = {
            hit.chunk.chunk_id: hit.chunk for hit in dense_hits
        }
        for hit in bm25_hits:
            chunk_map.setdefault(hit.chunk.chunk_id, hit.chunk)
        fused_chunks = [
            (chunk_map[chunk_id], score)
            for chunk_id, score in rrf_hits
            if chunk_id in chunk_map
        ]
        candidate_counts = {
            "dense": len(dense_hits),
            "bm25": len(bm25_hits),
            "rrf": len(rrf_hits),
            "dense_bm25_overlap": len(
                {hit.chunk.chunk_id for hit in dense_hits}
                & {hit.chunk.chunk_id for hit in bm25_hits}
            ),
            "union": len(chunk_map),
        }

        rerank_status = "disabled"
        rerank_used = False
        rerank_error: str | None = None
        rerank_tokens: dict[str, int] | None = None
        rerank_attempts = 0
        rerank_ms = 0.0
        final_hits: list[DenseHit]

        if reranker_enabled and self.reranker is not None and fused_chunks:
            candidates = fused_chunks[: self.settings.fused_top_k]
            rerank_started = time.perf_counter()
            result = self.reranker.rerank(
                question,
                [build_document_text(chunk) for chunk, _ in candidates],
                chunk_ids=[chunk.chunk_id for chunk, _ in candidates],
                top_n=final_k,
            )
            rerank_ms = 1000 * (time.perf_counter() - rerank_started)
            rerank_attempts = result.attempts
            rerank_tokens = result.token_usage
            if result.status == "success":
                rerank_status = "success"
                rerank_used = True
                by_id = {chunk.chunk_id: chunk for chunk, _ in candidates}
                final_hits = [
                    DenseHit(chunk=by_id[hit.chunk_id], score=hit.score)
                    for hit in result.hits
                    if hit.chunk_id in by_id
                ]
            else:
                rerank_status = "fallback"
                rerank_error = result.error
                final_hits = [
                    DenseHit(chunk=chunk, score=score)
                    for chunk, score in fused_chunks[:final_k]
                ]
        else:
            final_hits = [
                DenseHit(chunk=chunk, score=score)
                for chunk, score in fused_chunks[:final_k]
            ]

        final_hits = [
            hit
            for hit in final_hits
            if hit.chunk.status == DocumentStatus.ACTIVE
            and user_role in hit.chunk.allowed_roles
        ]
        latencies["rerank_ms"] = round(rerank_ms, 3)
        latencies["retrieval_total_ms"] = round(
            1000 * (time.perf_counter() - started), 3
        )
        return HybridResult(
            hits=final_hits,
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            rrf_hits=rrf_hits,
            rerank_status=rerank_status,
            rerank_used=rerank_used,
            rerank_error=rerank_error,
            rerank_token_usage=rerank_tokens,
            rerank_attempts=rerank_attempts,
            latencies_ms=latencies,
            candidate_counts=candidate_counts,
        )
