"""Naive RAG 上下文、引用与 Pipeline 测试。"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np

from enterpriseagent.config import Settings
from enterpriseagent.rag.citations import resolve_citations
from enterpriseagent.rag.context import build_context
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.embedding import EmbeddingBatch
from enterpriseagent.rag.retrieval.qdrant_index import DenseHit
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
    document_id: str = "HR-001",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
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
        char_start=10,
        char_end=10 + len(content),
        line_start=3,
        line_end=8,
        chunk_index=0,
        strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
        chunk_size=512,
        chunk_overlap=64,
        is_oversized=False,
    )


def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        dense_top_k=3,
        rag_max_context_chars=6000,
    )


class FakeEmbedder:
    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        return EmbeddingBatch(
            matrix=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            tokens=7,
            latency_ms=1.5,
        )


class FakeStore:
    def __init__(self, hits: list[DenseHit] | None = None, error: Exception | None = None) -> None:
        self.hits = hits or []
        self.error = error
        self.calls: list[tuple[Role, int]] = []

    def search(self, strategy, query_vector, user_role: Role, *, top_k: int = 10):
        self.calls.append((user_role, top_k))
        if self.error is not None:
            raise self.error
        return self.hits


class FakeLLM:
    def __init__(
        self,
        answer: GroundedAnswer | None = None,
        error: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.error = error
        self.calls = 0

    def structured_chat(self, messages, response_model, *, temperature=0.0):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            data=self.answer,
            usage=TokenUsage(
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
            ),
        )


def test_context_labels_dedup_and_metadata() -> None:
    first = make_chunk("chk_0000000000000001", "第一条正文")
    duplicate = make_chunk("chk_0000000000000001", "重复正文")
    second = make_chunk("chk_0000000000000002", "第二条正文", document_id="HR-002")

    context = build_context([first, duplicate, second])

    assert list(context.chunks_by_label) == ["C1", "C2"]
    assert context.chunks_by_label["C1"].content == "第一条正文"
    assert context.chunks_by_label["C2"].document_id == "HR-002"
    assert "文档编号: HR-001" in context.text
    assert "版本: 1.0" in context.text
    assert "行: 3-8" in context.text


def test_context_budget_skips_whole_chunk_without_truncation() -> None:
    first = make_chunk("chk_0000000000000011", "第一段完整正文。" * 3)
    second = make_chunk("chk_0000000000000012", "第二段完整正文。" * 20)
    one_block = build_context([first]).char_count
    context = build_context([first, second], max_chars=one_block)

    assert context.truncated is True
    assert list(context.chunks_by_label) == ["C1"]
    assert "C2" not in context.text
    assert second.content not in context.text


def test_context_does_not_split_table() -> None:
    table = "| 城市 | 标准 |\n| --- | --- |\n| 北京 | 400 |"
    chunk = make_chunk("chk_0000000000000021", table)
    context = build_context([chunk], max_chars=len(table) + 10)

    assert context.empty is True
    assert "北京" not in context.text


def test_citation_resolution_maps_and_deduplicates() -> None:
    chunk = make_chunk("chk_0000000000000031", "引用正文", section="二、标准")
    context = build_context([chunk])
    resolution = resolve_citations(["C1", "C1"], context, Role.EMPLOYEE)

    assert resolution.invalid == []
    assert resolution.duplicates == ["C1"]
    assert len(resolution.citations) == 1
    citation = resolution.citations[0]
    assert citation.label == "C1"
    assert citation.chunk_id == chunk.chunk_id
    assert citation.document_id == "HR-001"
    assert citation.section == "二、标准"
    assert citation.source_path.endswith("HR-001_v1.0.md")
    assert citation.line_start == 3


def test_citation_resolution_rejects_unknown_and_unauthorized() -> None:
    allowed = make_chunk("chk_0000000000000041", "公开正文")
    restricted = make_chunk(
        "chk_0000000000000042",
        "管理正文",
        roles=[Role.MANAGER, Role.ADMIN],
    )
    context = build_context([allowed, restricted])

    unknown = resolve_citations(["C9"], context, Role.EMPLOYEE)
    unauthorized = resolve_citations(["C2"], context, Role.EMPLOYEE)

    assert unknown.invalid == ["C9"]
    assert unknown.citations == []
    assert unauthorized.invalid == ["C2"]
    assert unauthorized.citations == []


def test_pipeline_success() -> None:
    chunk = make_chunk("chk_0000000000000051", "出差住宿标准为每晚 400 元。")
    store = FakeStore([DenseHit(chunk=chunk, score=0.9)])
    llm = FakeLLM(GroundedAnswer(answer="标准为 400 元 [C1]。", answerable=True, citations=["C1"]))
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    result = pipeline.answer("P5 员工北京住宿标准？", Role.EMPLOYEE, top_k=2)

    assert result.status == "success"
    assert result.answer == "标准为 400 元 [C1]。"
    assert result.citations[0].chunk_id == chunk.chunk_id
    assert result.scores[chunk.chunk_id] == 0.9
    assert result.token_usage["query_embedding"] == 7
    assert result.token_usage["llm_total"] == 30
    assert store.calls == [(Role.EMPLOYEE, 2)]


def test_pipeline_no_evidence_returns_insufficient_without_llm() -> None:
    llm = FakeLLM()
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore(),  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    result = pipeline.answer("公司是否提供免费晚餐？", Role.EMPLOYEE)

    assert result.status == "insufficient_evidence"
    assert result.citations == []
    assert llm.calls == 0


def test_pipeline_system_error_is_not_insufficient() -> None:
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore(error=RuntimeError("qdrant unavailable")),  # type: ignore[arg-type]
        llm_client=FakeLLM(),  # type: ignore[arg-type]
    )

    result = pipeline.answer("测试问题", Role.EMPLOYEE)

    assert result.status == "error"
    assert result.error is not None
    assert "qdrant unavailable" in result.error


def test_pipeline_answerable_without_valid_citation_is_error() -> None:
    chunk = make_chunk("chk_0000000000000061", "制度正文")
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore([DenseHit(chunk=chunk, score=0.8)]),  # type: ignore[arg-type]
        llm_client=FakeLLM(  # type: ignore[arg-type]
            GroundedAnswer(answer="答案", answerable=True, citations=[])
        ),
    )

    result = pipeline.answer("测试问题", Role.EMPLOYEE)

    assert result.status == "error"
    assert result.citations == []


def test_pipeline_unknown_citation_is_error() -> None:
    chunk = make_chunk("chk_0000000000000071", "制度正文")
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore([DenseHit(chunk=chunk, score=0.8)]),  # type: ignore[arg-type]
        llm_client=FakeLLM(  # type: ignore[arg-type]
            GroundedAnswer(answer="答案", answerable=True, citations=["C9"])
        ),
    )

    result = pipeline.answer("测试问题", Role.EMPLOYEE)

    assert result.status == "error"
    assert result.citations == []


def test_pipeline_not_answerable_with_citation_is_error() -> None:
    chunk = make_chunk("chk_0000000000000081", "制度正文")
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore([DenseHit(chunk=chunk, score=0.8)]),  # type: ignore[arg-type]
        llm_client=FakeLLM(  # type: ignore[arg-type]
            GroundedAnswer(answer="无法回答", answerable=False, citations=["C1"])
        ),
    )

    result = pipeline.answer("测试问题", Role.EMPLOYEE)

    assert result.status == "error"


def test_pipeline_not_answerable_without_citation_is_insufficient() -> None:
    chunk = make_chunk("chk_0000000000000091", "制度正文")
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore([DenseHit(chunk=chunk, score=0.8)]),  # type: ignore[arg-type]
        llm_client=FakeLLM(  # type: ignore[arg-type]
            GroundedAnswer(answer="无法回答", answerable=False, citations=[])
        ),
    )

    result = pipeline.answer("测试问题", Role.EMPLOYEE)

    assert result.status == "insufficient_evidence"
    assert result.citations == []


def test_retrieval_only_does_not_call_answer_llm() -> None:
    chunk = make_chunk("chk_0000000000000201", "制度正文")
    store = FakeStore([DenseHit(chunk=chunk, score=0.8)])
    llm = FakeLLM()
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        llm_client=llm,  # type: ignore[arg-type]
    )

    result = pipeline.retrieve("制度问题", Role.EMPLOYEE, top_k=3)

    assert result.status == "success"
    assert [item.chunk_id for item in result.chunks] == [chunk.chunk_id]
    assert result.scores[chunk.chunk_id] == 0.8
    assert result.token_usage["query_embedding"] == 7
    assert "query_embedding_ms" in result.latencies_ms
    assert "retrieval_ms" in result.latencies_ms
    assert llm.calls == 0


def test_retrieval_only_no_evidence() -> None:
    pipeline = NaiveRAGPipeline(
        settings=settings(),
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=FakeStore(),  # type: ignore[arg-type]
        llm_client=FakeLLM(),  # type: ignore[arg-type]
    )

    result = pipeline.retrieve("没有结果", Role.EMPLOYEE, top_k=3)

    assert result.status == "insufficient_evidence"
    assert result.chunks == []
