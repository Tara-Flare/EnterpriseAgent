"""Advanced RAG：BM25、RRF、Reranker 与 Hybrid 测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from enterpriseagent.config import Settings
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import BM25Hit, BM25Retriever, tokenize
from enterpriseagent.rag.retrieval.embedding import EmbeddingBatch
from enterpriseagent.rag.retrieval.fusion import reciprocal_rank_fusion
from enterpriseagent.rag.retrieval.hybrid import HybridResult, HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import DenseHit
from enterpriseagent.rag.retrieval.rerank import (
    DashScopeReranker,
    parse_rerank_response,
)
from enterpriseagent.rag.schemas import GroundedAnswer
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage


def make_chunk(
    chunk_id: str,
    content: str,
    *,
    section: str = "一、总则",
    roles: list[Role] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="HR-001",
        title="测试制度",
        content=content,
        section=section,
        section_index=0,
        version="1.0",
        effective_date=date(2026, 1, 1),
        status=status,
        allowed_roles=roles or [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path="data/documents/hr/HR-001_v1.0.md",
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )


def settings(**overrides) -> Settings:
    data = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "dashscope_api_key": "fake-dashscope",
        "dashscope_base_url": "https://example.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "dense_top_k": 5,
        "bm25_top_k": 5,
        "rrf_k": 60,
        "fused_top_k": 5,
        "final_top_k": 3,
        "use_reranker": True,
        "rerank_max_retries": 0,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


def test_jieba_tokenizer_keeps_chinese_english_and_ids() -> None:
    tokens = tokenize("P5 员工在上海出差，适用 FIN-001 制度。")

    assert "p5" in tokens
    assert "员工" in tokens
    assert "上海" in tokens
    assert "fin-001" in tokens
    assert tokenize("P5 员工在上海出差") == tokenize("P5 员工在上海出差")


def test_bm25_chinese_search_permission_and_active_filter() -> None:
    chunks = [
        make_chunk("chk_0000000000000001", "差旅住宿报销标准：上海 500 元"),
        make_chunk("chk_0000000000000002", "IT 系统发布窗口：每周四 20:00-22:00"),
        make_chunk(
            "chk_0000000000000003",
            "年度预算审批",
            roles=[Role.MANAGER, Role.ADMIN],
        ),
        make_chunk(
            "chk_0000000000000004",
            "差旅住宿报销旧标准",
            status=DocumentStatus.DRAFT,
        ),
    ]
    retriever = BM25Retriever(chunks)

    employee = retriever.search("差旅住宿报销", Role.EMPLOYEE, top_k=5)
    manager_budget = retriever.search("年度预算", Role.MANAGER, top_k=5)
    employee_budget = retriever.search("年度预算", Role.EMPLOYEE, top_k=5)
    no_match = retriever.search("完全无关的词汇", Role.EMPLOYEE, top_k=5)

    assert [hit.chunk.chunk_id for hit in employee] == ["chk_0000000000000001"]
    assert all(hit.score > 0 for hit in employee)
    assert [hit.chunk.chunk_id for hit in manager_budget] == ["chk_0000000000000003"]
    assert employee_budget == []
    assert no_match == []
    assert retriever.document_count == 3


def test_rrf_formula_dedup_and_tie_break() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c", "b"]], k=60, top_k=3)

    assert [item[0] for item in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    tie = reciprocal_rank_fusion([["b", "a"], ["a", "b"]], k=60, top_k=2)
    assert [item[0] for item in tie] == ["a", "b"]


def test_parse_rerank_response_validates_and_maps() -> None:
    payload = {
        "output": {
            "results": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.5},
            ]
        },
        "usage": {"total_tokens": 12},
    }
    hits, error = parse_rerank_response(payload, ["a", "b"], 2)

    assert error is None
    assert hits is not None
    assert [hit.chunk_id for hit in hits] == ["b", "a"]
    assert [hit.score for hit in hits] == [0.9, 0.5]


@pytest.mark.parametrize(
    "payload",
    [
        {"output": {"results": [{"index": 2, "relevance_score": 0.5}]}},
        {"output": {"results": [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}]}},
        {"output": {"results": [{"index": 0, "relevance_score": float("nan")}]}},
    ],
)
def test_parse_rerank_response_rejects_invalid_payloads(payload: dict) -> None:
    hits, error = parse_rerank_response(payload, ["a"], 1)
    assert hits is None
    assert error is not None


def test_reranker_success_and_fallback() -> None:
    def success_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.4},
                    ]
                },
                "usage": {"total_tokens": 42},
                "request_id": "req-1",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(success_handler)) as client:
        reranker = DashScopeReranker(client, settings())
        result = reranker.rerank(
            "上海住宿标准",
            ["文档一", "文档二"],
            chunk_ids=["a", "b"],
            top_n=2,
        )
    assert result.status == "success"
    assert [hit.chunk_id for hit in result.hits] == ["b", "a"]
    assert result.token_usage == {"total": 42}
    assert result.request_id == "req-1"

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
        reranker = DashScopeReranker(client, settings())
        fallback = reranker.rerank(
            "上海住宿标准",
            ["文档一", "文档二"],
            chunk_ids=["a", "b"],
            top_n=2,
        )
    assert fallback.status == "fallback"
    assert fallback.hits == []
    assert fallback.error == "HTTP 500"


class FakeStore:
    def __init__(self, dense_hits: list[DenseHit]) -> None:
        self.dense_hits = dense_hits
        self.calls: list[tuple[Role, int]] = []

    def search(self, strategy, query_vector, role: Role, *, top_k: int = 10):
        self.calls.append((role, top_k))
        return self.dense_hits[:top_k]


class FakeReranker:
    def __init__(self, result) -> None:
        self.result = result

    def rerank(self, query, documents, *, chunk_ids, top_n):
        return self.result


def test_hybrid_success_and_fallback() -> None:
    c1 = make_chunk("chk_0000000000000011", "差旅住宿报销标准：上海 500 元")
    c2 = make_chunk("chk_0000000000000012", "差旅报销需要出差审批")
    from enterpriseagent.rag.retrieval.rerank import RerankHit, RerankResult

    store = FakeStore([DenseHit(chunk=c1, score=0.9)])
    bm25 = BM25Retriever([c1, c2])
    hybrid = HybridRetriever(
        store=store,  # type: ignore[arg-type]
        bm25_by_strategy={ChunkStrategy.MARKDOWN_STRUCTURE: bm25},
        settings=settings(),
        reranker=FakeReranker(  # type: ignore[arg-type]
            RerankResult(
                status="success",
                hits=[
                    RerankHit(chunk_id=c2.chunk_id, score=0.8, source_index=0),
                    RerankHit(chunk_id=c1.chunk_id, score=0.7, source_index=1),
                ],
                token_usage={"total": 20},
            )
        ),
    )
    result = hybrid.search(
        "差旅报销上海标准",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        Role.EMPLOYEE,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        final_top_k=2,
    )
    assert result.rerank_status == "success"
    assert result.rerank_used is True
    assert [hit.chunk.chunk_id for hit in result.hits] == [c2.chunk_id, c1.chunk_id]
    assert result.rerank_token_usage == {"total": 20}
    assert store.calls[0][1] == settings().dense_top_k

    fallback = HybridRetriever(
        store=store,  # type: ignore[arg-type]
        bm25_by_strategy={ChunkStrategy.MARKDOWN_STRUCTURE: bm25},
        settings=settings(),
        reranker=FakeReranker(  # type: ignore[arg-type]
            RerankResult(status="fallback", error="HTTP 500")
        ),
    ).search(
        "差旅报销上海标准",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        Role.EMPLOYEE,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        final_top_k=2,
    )
    assert fallback.rerank_status == "fallback"
    assert fallback.rerank_used is False
    assert fallback.rerank_error == "HTTP 500"
    assert fallback.hits


class FakeEmbedder:
    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        return EmbeddingBatch(
            matrix=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            tokens=3,
            latency_ms=0.0,
        )


class FakeLLM:
    def structured_chat(self, messages, response_model, *, temperature=0.0):
        return SimpleNamespace(
            data=GroundedAnswer(answer="答案 [C1]", answerable=True, citations=["C1"]),
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class FakeHybrid:
    def search(self, *args, **kwargs) -> HybridResult:
        chunk = make_chunk("chk_0000000000000021", "制度正文")
        return HybridResult(
            hits=[DenseHit(chunk=chunk, score=0.7)],
            dense_hits=[DenseHit(chunk=chunk, score=0.8)],
            bm25_hits=[BM25Hit(chunk=chunk, score=1.2)],
            rrf_hits=[(chunk.chunk_id, 0.03)],
            rerank_status="success",
            rerank_used=True,
            rerank_error=None,
            rerank_token_usage={"total": 9},
            rerank_attempts=1,
            latencies_ms={"dense_ms": 1.0, "bm25_ms": 2.0, "rerank_ms": 3.0},
            candidate_counts={"dense": 1, "bm25": 1, "rrf": 1, "union": 1},
        )


def test_advanced_pipeline_returns_retrieval_details() -> None:
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore([]),  # type: ignore[arg-type]
        llm_client=FakeLLM(),  # type: ignore[arg-type]
        hybrid_retriever=FakeHybrid(),  # type: ignore[arg-type]
    )

    result = pipeline.answer(
        "测试问题",
        Role.EMPLOYEE,
        mode="advanced",
        top_k=1,
    )

    assert result.status == "success"
    assert result.retrieval_details is not None
    assert result.retrieval_details["rerank_status"] == "success"
    assert result.token_usage["rerank"] == 9
