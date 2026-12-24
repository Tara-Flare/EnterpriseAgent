"""P5.4 多格式文档接入 RAG 与 Agent 的离线回归测试。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from enterpriseagent.agent import (
    AgentDependencies,
    run_adaptive,
    run_agent,
    run_agentic,
)
from enterpriseagent.agent.router import (
    AdaptiveRouteDecision,
    RouteName,
    RouteOutcome,
)
from enterpriseagent.api.service import build_chat_response
from enterpriseagent.config import Settings
from enterpriseagent.rag.citations import resolve_citations
from enterpriseagent.rag.context import build_context
from enterpriseagent.rag.knowledge_sources import (
    DEFAULT_DOCLING_CHUNK_FILES,
    VERIFY_DOCLING_CHUNK_FILES,
    VERIFY_DOCUMENT_IDS,
    parse_docling_chunk_files,
    parse_document_ids,
    parse_source_file_ids,
    parse_source_formats,
)
from enterpriseagent.rag.lazy import LazyRAGPipeline
from enterpriseagent.rag.pipeline import NaiveRAGPipeline
from enterpriseagent.rag.retrieval.bm25 import BM25Retriever
from enterpriseagent.rag.retrieval.embedding import EmbeddingBatch
from enterpriseagent.rag.retrieval.evidence_dedup import (
    deduplicate_evidence_candidates,
)
from enterpriseagent.rag.retrieval.hybrid import HybridRetriever
from enterpriseagent.rag.retrieval.qdrant_index import (
    DOCLING_COLLECTION_NAME,
    QdrantIndexError,
    QdrantVectorStore,
)
from enterpriseagent.rag.retrieval.rerank import RerankHit, RerankResult
from enterpriseagent.rag.schemas import GroundedAnswer
from enterpriseagent.schemas.agent import (
    AgentIntent,
    AgentResult,
    AgentStatus,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy, SourceProvenance
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import (
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)
from enterpriseagent.tools.business import UserContext

USER = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.example.com",
        "llm_model": "test-model",
        "embedding_dimension": 4,
        "dense_top_k": 10,
        "bm25_top_k": 10,
        "rrf_k": 60,
        "fused_top_k": 10,
        "final_top_k": 10,
        "use_reranker": False,
        "rag_max_context_chars": 12000,
    }
    data.update(overrides)
    return Settings(_env_file=None, **data)  # type: ignore[call-arg]


class FakeEmbedder:
    model = "fake-model-v1"
    batch_size = 10

    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        _ = kind
        rows = []
        for text in texts:
            if "北京" in text or "住宿" in text:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "审批" in text:
                rows.append([0.0, 1.0, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0, 0.0])
        return EmbeddingBatch(
            matrix=np.asarray(rows, dtype="float32"),
            tokens=len(texts),
            latency_ms=0.0,
        )


class FakeLLM:
    def __init__(self, answer: str = "北京住宿标准为 550 元 [C1]。") -> None:
        self.answer = answer
        self.structured_calls = 0

    def structured_chat(self, messages, response_model, *, temperature=0.0):
        _ = messages, response_model, temperature
        self.structured_calls += 1
        return SimpleNamespace(
            data=GroundedAnswer(
                answer=self.answer,
                answerable=True,
                citations=["C1"],
            ),
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        )


class FakeReranker:
    def __init__(self) -> None:
        self.documents: list[str] = []
        self.chunk_ids: list[str] = []

    def rerank(self, query, documents, *, chunk_ids, top_n):
        _ = query
        self.documents = list(documents)
        self.chunk_ids = list(chunk_ids)
        return RerankResult(
            status="success",
            hits=[
                RerankHit(
                    chunk_id=chunk_id,
                    score=1.0 - index * 0.1,
                    source_index=index,
                )
                for index, chunk_id in enumerate(chunk_ids[:top_n])
            ],
            token_usage={"total": 3},
        )


def make_markdown_chunk(
    chunk_id: str,
    content: str,
    *,
    document_id: str = "FIN-001",
    title: str = "差旅费用管理制度",
    version: str = "2.0",
    section: str = "二、住宿标准",
    roles: list[Role] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        title=title,
        content=content,
        section=section,
        section_index=1,
        version=version,
        effective_date=date(2026, 1, 1),
        status=status,
        allowed_roles=roles or [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path=f"data/documents/finance/{document_id}_v{version}.md",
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


def make_docling_chunk(
    chunk_id: str,
    content: str,
    *,
    document_id: str = "FIN-001",
    title: str = "差旅费用管理制度",
    version: str = "2.0",
    section: str = "二、住宿标准",
    source_format: str = "pdf",
    page_numbers: list[int] | None = None,
    sheet_name: str | None = None,
    cell_range: str | None = None,
    roles: list[Role] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    source_file_id: str | None = None,
) -> Chunk:
    if page_numbers is None:
        page_numbers = [1] if source_format == "pdf" else []
    provenance: list[SourceProvenance] = []
    if source_format == "pdf":
        provenance = [
            SourceProvenance(
                item_ref="#/tables/0",
                item_label="table",
                provenance_scope="table_item",
                page_no=page,
                bbox=[0.0, 0.0, 10.0, 10.0],
                bbox_unit="pdf_points",
                coord_origin="TOPLEFT",
                charspan=[0, 0],
            )
            for page in page_numbers
        ]
        source_path = "data/document_samples/source/FIN-001_travel_policy.pdf"
    elif source_format == "xlsx":
        provenance = [
            SourceProvenance(
                item_ref="#/tables/0",
                item_label="table",
                provenance_scope="table_item",
                sheet_name=sheet_name or "住宿标准",
                sheet_index=1,
                cell_range=cell_range or "A1:E5",
                bbox=[0.0, 0.0, 5.0, 5.0],
                bbox_unit="cell_index",
                coord_origin="TOPLEFT",
                charspan=[0, 0],
            )
        ]
        source_path = "data/document_samples/source/FIN-001_travel_standards.xlsx"
    else:
        provenance = [
            SourceProvenance(
                item_ref="#/tables/0",
                item_label="table",
                provenance_scope="table_item",
            )
        ]
        source_path = "data/document_samples/source/HR-003_leave_policy.docx"
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        title=title,
        content=content,
        section=section,
        section_index=1,
        version=version,
        effective_date=date(2026, 1, 1),
        status=status,
        allowed_roles=roles or [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path=source_path,
        char_start=0,
        char_end=len(content),
        line_start=1,
        line_end=2,
        chunk_index=0,
        strategy=ChunkStrategy.DOCLING_HYBRID,
        chunk_size=512,
        chunk_overlap=0,
        is_oversized=False,
        source_format=source_format,
        source_file_id=source_file_id
        or f"{source_format}:{source_path}:hash",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_item_refs=["#/tables/0"],
        provenance=provenance,
        page_numbers=page_numbers,
        headings=[section],
        captions=[],
        table_context_refs=[],
        contextualized_text=f"{title}\n{section}\n{content}",
        tokenizer_name="fake-tokenizer",
        tokenizer_class="FakeTokenizer",
        tokenizer_approximation=True,
        token_budget=512,
        token_count=len(content),
        raw_token_count=len(content),
        sample_identity="simulated-enterprise-sample",
        location_basis="chunk_local",
    )


def write_jsonl(path: Path, chunks: list[Chunk]) -> None:
    path.write_text(
        "\n".join(
            json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False)
            for chunk in chunks
        )
        + "\n",
        encoding="utf-8",
    )


def setup_store(
    tmp_path: Path,
    settings: Settings,
    *,
    markdown_chunks: list[Chunk] | None = None,
    docling_chunks: list[Chunk] | None = None,
) -> tuple[QdrantVectorStore, QdrantClient]:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    store = QdrantVectorStore(settings, client=client)
    embedder = FakeEmbedder()
    if markdown_chunks:
        store.build(markdown_chunks, ChunkStrategy.MARKDOWN_STRUCTURE, embedder)
    if docling_chunks:
        store.build_docling(docling_chunks, embedder)
    return store, client


def test_docling_dense_retrieval_filters_permissions_status_and_missing_collection(
    tmp_path: Path,
) -> None:
    settings = make_settings(knowledge_source="docling")
    doc_chunks = [
        make_docling_chunk("chk_0000000000000401", "A 北京住宿标准 550 元"),
        make_docling_chunk(
            "chk_0000000000000402",
            "A 管理专用住宿标准",
            roles=[Role.MANAGER, Role.ADMIN],
        ),
        make_docling_chunk(
            "chk_0000000000000403",
            "A 已过期住宿标准",
            status=DocumentStatus.EXPIRED,
        ),
    ]
    store, client = setup_store(tmp_path, settings, docling_chunks=doc_chunks)
    try:
        assert store.collection_name(ChunkStrategy.DOCLING_HYBRID) == DOCLING_COLLECTION_NAME
        assert store.count(ChunkStrategy.DOCLING_HYBRID) == 3
        employee_hits = store.search(
            ChunkStrategy.DOCLING_HYBRID,
            np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
            Role.EMPLOYEE,
            top_k=10,
        )
        manager_hits = store.search(
            ChunkStrategy.DOCLING_HYBRID,
            np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
            Role.MANAGER,
            top_k=10,
        )
        assert [hit.chunk.chunk_id for hit in employee_hits] == [
            "chk_0000000000000401"
        ]
        assert {hit.chunk.chunk_id for hit in manager_hits} == {
            "chk_0000000000000401",
            "chk_0000000000000402",
        }
        assert all(hit.chunk.status == DocumentStatus.ACTIVE for hit in manager_hits)
    finally:
        client.close()

    empty_store, empty_client = setup_store(tmp_path / "empty", settings)
    try:
        with pytest.raises(QdrantIndexError, match="不存在"):
            empty_store.search(
                ChunkStrategy.DOCLING_HYBRID,
                np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
                Role.EMPLOYEE,
            )
    finally:
        empty_client.close()


def test_docling_bm25_loads_multiple_jsonl_and_filters(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_jsonl(
        first,
        [
            make_docling_chunk(
                "chk_0000000000000411",
                "A 北京住宿标准 550 元",
            ),
            make_docling_chunk(
                "chk_0000000000000412",
                "A 机密预算",
                roles=[Role.MANAGER, Role.ADMIN],
            ),
        ],
    )
    write_jsonl(
        second,
        [
            make_docling_chunk(
                "chk_0000000000000413",
                "B 上海住宿标准 500 元",
            ),
            make_docling_chunk(
                "chk_0000000000000414",
                "A 过期住宿标准",
                status=DocumentStatus.EXPIRED,
            ),
        ],
    )

    retriever = BM25Retriever.from_jsonl_files(
        [first, second],
        expected_strategy=ChunkStrategy.DOCLING_HYBRID,
    )
    assert retriever.document_count == 3
    employee_hits = retriever.search("北京住宿标准", Role.EMPLOYEE, top_k=10)
    manager_hits = retriever.search("机密预算", Role.MANAGER, top_k=10)
    employee_ids = [hit.chunk.chunk_id for hit in employee_hits]
    manager_ids = [hit.chunk.chunk_id for hit in manager_hits]
    assert employee_ids[0] == "chk_0000000000000411"
    assert "chk_0000000000000412" not in employee_ids
    assert "chk_0000000000000414" not in employee_ids
    assert manager_ids[0] == "chk_0000000000000412"
    assert "chk_0000000000000414" not in manager_ids
    assert retriever.search("机密预算", Role.EMPLOYEE, top_k=10) == []

    duplicate = tmp_path / "duplicate.jsonl"
    write_jsonl(
        duplicate,
        [make_docling_chunk("chk_0000000000000411", "A 重复")],
    )
    with pytest.raises(ValueError, match="Chunk ID 重复"):
        BM25Retriever.from_jsonl_files([first, duplicate])

    markdown_file = tmp_path / "markdown.jsonl"
    write_jsonl(
        markdown_file,
        [make_markdown_chunk("chk_0000000000000415", "A 制度")],
    )
    with pytest.raises(ValueError, match="期望策略 docling_hybrid"):
        BM25Retriever.from_jsonl_files(
            [markdown_file],
            expected_strategy=ChunkStrategy.DOCLING_HYBRID,
        )
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Chunk 文件为空"):
        BM25Retriever.from_jsonl_files([empty])


def test_hybrid_union_uses_single_rrf_dedup_and_reranker_gets_only_authorized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_settings(
        knowledge_source="markdown+docling",
        use_reranker=True,
    )
    markdown_chunks = [
        make_markdown_chunk(
            "chk_0000000000000421",
            "# 差旅费用管理制度\n\n## 二、住宿标准\n\n北京 400/550/800，住宿标准。",
        ),
        make_markdown_chunk(
            "chk_0000000000000422",
            "# 差旅费用管理制度\n\n## 三、金额计算规则\n\n住宿上限等于标准乘晚数。",
            section="三、金额计算规则",
        ),
    ]
    docling_chunks = [
        make_docling_chunk(
            "chk_0000000000000423",
            "北京 400/550/800，住宿标准。",
        ),
        make_docling_chunk(
            "chk_0000000000000424",
            "住宿上限等于标准乘晚数。",
            section="三、金额计算规则",
        ),
        make_docling_chunk(
            "chk_0000000000000425",
            "A 管理专用住宿标准 999",
            roles=[Role.MANAGER, Role.ADMIN],
        ),
        make_docling_chunk(
            "chk_0000000000000426",
            "A 过期住宿标准",
            status=DocumentStatus.EXPIRED,
        ),
    ]
    store, client = setup_store(
        tmp_path,
        settings,
        markdown_chunks=markdown_chunks,
        docling_chunks=docling_chunks,
    )
    import enterpriseagent.rag.retrieval.hybrid as hybrid_module

    original_rrf = hybrid_module.reciprocal_rank_fusion
    rrf_calls: list[int] = []

    def counted_rrf(rankings, *, k=60, top_k=20):
        rrf_calls.append(len(rankings))
        return original_rrf(rankings, k=k, top_k=top_k)

    monkeypatch.setattr(hybrid_module, "reciprocal_rank_fusion", counted_rrf)
    reranker = FakeReranker()
    hybrid = HybridRetriever(
        store=store,
        bm25_by_strategy={
            ChunkStrategy.MARKDOWN_STRUCTURE: BM25Retriever(markdown_chunks),
            ChunkStrategy.DOCLING_HYBRID: BM25Retriever(docling_chunks),
        },
        settings=settings,
        reranker=reranker,  # type: ignore[arg-type]
    )
    try:
        result = hybrid.search(
            "北京住宿标准",
            np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
            Role.EMPLOYEE,
            "markdown+docling",
            final_top_k=5,
        )
    finally:
        client.close()

    assert rrf_calls == [4]
    assert result.strategies == (
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkStrategy.DOCLING_HYBRID,
    )
    assert result.candidate_counts["deduplicated"] >= 1
    assert "chk_0000000000000425" not in reranker.chunk_ids
    assert "chk_0000000000000426" not in reranker.chunk_ids
    assert all(
        "管理专用" not in document and "过期" not in document
        for document in reranker.documents
    )
    hit_ids = {hit.chunk.chunk_id for hit in result.hits}
    assert not {
        "chk_0000000000000421",
        "chk_0000000000000423",
    }.issubset(hit_ids)
    assert all(hit.chunk.status == DocumentStatus.ACTIVE for hit in result.hits)
    assert all(Role.EMPLOYEE in hit.chunk.allowed_roles for hit in result.hits)
    # 同一制度不同章节仍可保留。
    assert any(hit.chunk.section == "三、金额计算规则" for hit in result.hits)


def test_pipeline_knowledge_source_selection_union_and_default_compatibility(
    tmp_path: Path,
) -> None:
    markdown_chunks = [
        make_markdown_chunk(
            "chk_0000000000000431",
            "北京 400/550/800，住宿标准。",
        ),
        make_markdown_chunk(
            "chk_0000000000000432",
            "住宿上限等于标准乘晚数。",
            section="三、金额计算规则",
        ),
        make_markdown_chunk(
            "chk_0000000000000436",
            "住宿报销材料包括发票与审批记录。",
            section="五、报销材料",
        ),
    ]
    docling_chunks = [
        make_docling_chunk(
            "chk_0000000000000433",
            "北京 400/550/800，住宿标准。",
        ),
        make_docling_chunk(
            "chk_0000000000000434",
            "住宿上限等于标准乘晚数。",
            section="三、金额计算规则",
        ),
        make_docling_chunk(
            "chk_0000000000000435",
            "北京审批流程 直属主管到部门负责人。",
            section="四、出差审批",
            page_numbers=[2],
        ),
    ]
    default_settings = make_settings()
    union_settings = make_settings(knowledge_source="markdown+docling")
    docling_settings = make_settings(knowledge_source="docling")
    store, client = setup_store(
        tmp_path,
        union_settings,
        markdown_chunks=markdown_chunks,
        docling_chunks=docling_chunks,
    )
    embedder = FakeEmbedder()
    try:
        default_pipeline = NaiveRAGPipeline(
            settings=default_settings,
            embedder=embedder,  # type: ignore[arg-type]
            store=store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
        )
        default_result = default_pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="naive",
            top_k=5,
        )
        assert default_result.strategy is ChunkStrategy.MARKDOWN_STRUCTURE
        assert default_result.chunks
        assert all(
            chunk.strategy == ChunkStrategy.MARKDOWN_STRUCTURE
            for chunk in default_result.chunks
        )

        docling_pipeline = NaiveRAGPipeline(
            settings=docling_settings,
            embedder=embedder,  # type: ignore[arg-type]
            store=store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
        )
        docling_result = docling_pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="naive",
            top_k=5,
        )
        assert docling_result.strategy is ChunkStrategy.DOCLING_HYBRID
        assert docling_result.chunks
        assert all(
            chunk.strategy == ChunkStrategy.DOCLING_HYBRID
            for chunk in docling_result.chunks
        )

        hybrid = HybridRetriever(
            store=store,
            bm25_by_strategy={
                ChunkStrategy.MARKDOWN_STRUCTURE: BM25Retriever(markdown_chunks),
                ChunkStrategy.DOCLING_HYBRID: BM25Retriever(docling_chunks),
            },
            settings=union_settings,
            reranker=None,
        )
        union_pipeline = NaiveRAGPipeline(
            settings=union_settings,
            embedder=embedder,  # type: ignore[arg-type]
            store=store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
            hybrid_retriever=hybrid,
        )
        naive_union = union_pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="naive",
            top_k=10,
        )
        advanced_union = union_pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="advanced",
            top_k=10,
        )
        assert naive_union.retrieval_details is not None
        assert naive_union.retrieval_details["strategies"] == [
            "markdown_structure",
            "docling_hybrid",
        ]
        assert advanced_union.retrieval_details is not None
        assert advanced_union.retrieval_details["strategies"] == [
            "markdown_structure",
            "docling_hybrid",
        ]
        for result in (naive_union, advanced_union):
            assert result.strategy is ChunkStrategy.MARKDOWN_STRUCTURE
            ids = {chunk.chunk_id for chunk in result.chunks}
            assert not {
                "chk_0000000000000431",
                "chk_0000000000000433",
            }.issubset(ids)
            assert not {
                "chk_0000000000000432",
                "chk_0000000000000434",
            }.issubset(ids)
            assert ids & {"chk_0000000000000432", "chk_0000000000000434"}
            assert "chk_0000000000000435" in ids
            assert "chk_0000000000000436" in ids
            assert any(
                chunk.strategy == ChunkStrategy.MARKDOWN_STRUCTURE
                for chunk in result.chunks
            )
            assert any(
                chunk.strategy == ChunkStrategy.DOCLING_HYBRID
                for chunk in result.chunks
            )
    finally:
        client.close()


def test_docling_single_strategy_dedups_pdf_xlsx_same_section(
    tmp_path: Path,
) -> None:
    settings = make_settings(knowledge_source="docling")
    docling_chunks = [
        make_docling_chunk(
            "chk_0000000000000491",
            "北京 400/550/800，住宿标准。",
            source_format="pdf",
        ),
        make_docling_chunk(
            "chk_0000000000000492",
            "北京 400/550/800，住宿标准。",
            source_format="xlsx",
            sheet_name="住宿标准",
            cell_range="A1:E5",
        ),
    ]
    store, client = setup_store(
        tmp_path,
        settings,
        docling_chunks=docling_chunks,
    )
    try:
        pipeline = NaiveRAGPipeline(
            settings=settings,
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            store=store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
        )
        result = pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="naive",
            top_k=5,
        )
        assert result.status == "success"
        assert len(result.chunks) == 1
        assert result.chunks[0].document_id == "FIN-001"
        assert result.retrieval_details is not None
        assert result.retrieval_details["deduplicated"] == 1
    finally:
        client.close()


def test_deduplicate_evidence_keeps_different_sections_and_documents() -> None:
    base = make_docling_chunk(
        "chk_0000000000000441",
        "北京 400/550/800，住宿标准。",
    )
    duplicate = make_markdown_chunk(
        "chk_0000000000000442",
        "北京 400/550/800，住宿标准。",
    )
    same_doc_other_section = make_docling_chunk(
        "chk_0000000000000443",
        "住宿上限等于标准乘晚数。",
        section="三、金额计算规则",
    )
    other_doc = make_docling_chunk(
        "chk_0000000000000444",
        "北京 400/550/800，住宿标准。",
        document_id="HR-003",
        version="1.0",
        title="考勤与请假管理制度",
    )
    kept, removed = deduplicate_evidence_candidates(
        [
            (base, 0.9),
            (duplicate, 0.8),
            (same_doc_other_section, 0.7),
            (other_doc, 0.6),
        ]
    )
    assert removed == 1
    assert {chunk.chunk_id for chunk, _ in kept} == {
        "chk_0000000000000441",
        "chk_0000000000000443",
        "chk_0000000000000444",
    }


def test_context_and_citations_preserve_pdf_xlsx_docx_provenance() -> None:
    pdf_chunk = make_docling_chunk(
        "chk_0000000000000451",
        "北京 400/550/800，住宿标准。",
        page_numbers=[1, 2],
    )
    xlsx_chunk = make_docling_chunk(
        "chk_0000000000000452",
        "| 城市 | 金额 |\n| 北京 | 550 |",
        source_format="xlsx",
        section="住宿标准",
        sheet_name="住宿标准",
        cell_range="A1:E5",
    )
    docx_chunk = make_docling_chunk(
        "chk_0000000000000453",
        "考勤方式：本人亲自在考勤系统打卡。",
        document_id="HR-003",
        title="考勤与请假管理制度",
        version="1.0",
        source_format="docx",
        section="考勤规则",
        page_numbers=[],
    )
    context = build_context([pdf_chunk, xlsx_chunk, docx_chunk])
    assert "页码: 1,2" in context.text
    assert "工作表: 住宿标准" in context.text
    assert "单元格: A1:E5" in context.text
    assert "章节: 考勤规则" in context.text
    assert "格式: pdf" in context.text
    assert "格式: xlsx" in context.text
    assert "格式: docx" in context.text
    assert "行:" not in context.text

    pdf_resolution = resolve_citations(["C1"], context, Role.EMPLOYEE)
    xlsx_resolution = resolve_citations(["C2"], context, Role.EMPLOYEE)
    docx_resolution = resolve_citations(["C3"], context, Role.EMPLOYEE)
    pdf_citation = pdf_resolution.citations[0]
    xlsx_citation = xlsx_resolution.citations[0]
    docx_citation = docx_resolution.citations[0]
    assert pdf_citation.source_format == "pdf"
    assert pdf_citation.page_numbers == [1, 2]
    assert pdf_citation.provenance[0].page_no == 1
    assert pdf_citation.sheet_name is None
    assert pdf_citation.cell_range is None
    assert xlsx_citation.source_format == "xlsx"
    assert xlsx_citation.page_numbers == []
    assert xlsx_citation.sheet_name == "住宿标准"
    assert xlsx_citation.cell_range == "A1:E5"
    assert xlsx_citation.provenance[0].bbox_unit == "cell_index"
    assert docx_citation.source_format == "docx"
    assert docx_citation.page_numbers == []
    assert docx_citation.sheet_name is None
    assert docx_citation.cell_range is None
    assert docx_citation.section == "考勤规则"
    assert pdf_citation.source_file_id == pdf_chunk.source_file_id

    legacy_chunk = make_markdown_chunk(
        "chk_0000000000000454",
        "Markdown 制度正文。",
    )
    legacy_context = build_context([legacy_chunk])
    legacy_citation = resolve_citations(
        ["C1"],
        legacy_context,
        Role.EMPLOYEE,
    ).citations[0]
    legacy_dump = legacy_citation.model_dump(mode="json")
    assert "source_format" not in legacy_dump
    assert "page_numbers" not in legacy_dump
    assert "provenance" not in legacy_dump
    assert legacy_dump["source_path"].endswith(".md")
    assert "行:" in legacy_context.text

    result = AgentResult(
        status=AgentStatus.SUCCESS,
        question="北京住宿标准？",
        intent=AgentIntent.AGENTIC,
        answer="北京住宿标准为 550 元 [C1]。",
        citations=[pdf_citation],
    )
    chat = build_chat_response(result, request_id="req-p54")
    dumped = chat.model_dump(mode="json")
    citation_payload = dumped["citations"][0]
    assert citation_payload["source_format"] == "pdf"
    assert citation_payload["page_numbers"] == [1, 2]
    assert citation_payload["source_file_id"] == pdf_chunk.source_file_id
    assert "source_path" not in citation_payload


def test_agent_paths_use_configured_docling_knowledge_source(
    tmp_path: Path,
) -> None:
    settings = make_settings(knowledge_source="docling")
    doc_chunks = [
        make_docling_chunk(
            "chk_0000000000000461",
            "北京 400/550/800，住宿标准。",
            page_numbers=[1],
        )
    ]
    store, client = setup_store(tmp_path, settings, docling_chunks=doc_chunks)
    hybrid = HybridRetriever(
        store=store,
        bm25_by_strategy={
            ChunkStrategy.DOCLING_HYBRID: BM25Retriever(doc_chunks)
        },
        settings=settings,
        reranker=None,
    )
    pipeline = NaiveRAGPipeline(
        settings=settings,
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        store=store,
        llm_client=FakeLLM(),  # type: ignore[arg-type]
        hybrid_retriever=hybrid,
    )
    try:
        class AgentLLM:
            def chat_with_tools(self, messages, tools, **kwargs):
                _ = messages, tools, kwargs
                return ToolCallResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call-knowledge",
                            name="search_knowledge",
                            arguments={},
                        )
                    ],
                    model="fake-model",
                    usage=TokenUsage(
                        prompt_tokens=2,
                        completion_tokens=1,
                        total_tokens=3,
                    ),
                    latency_ms=1.0,
                    finish_reason="tool_calls",
                )

            def structured_chat(self, messages, response_model, **kwargs):
                _ = messages, response_model, kwargs
                return SimpleNamespace(
                    data=GroundedAnswer(
                        answer="北京住宿标准为 550 元 [C1]。",
                        answerable=True,
                        citations=["C1"],
                    ),
                    usage=TokenUsage(
                        prompt_tokens=5,
                        completion_tokens=2,
                        total_tokens=7,
                    ),
                )

        deps = AgentDependencies(
            llm_client=AgentLLM(),  # type: ignore[arg-type]
            rag_pipeline=pipeline,
            db_client=object(),  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 23),
        )
        single = run_agent("北京住宿标准是多少？", deps)
        assert single.status is AgentStatus.SUCCESS
        assert single.intent is AgentIntent.KNOWLEDGE
        assert single.citations[0].source_format == "pdf"
        assert single.citations[0].page_numbers == [1]
        single_chunks = single.knowledge_chunks or (
            single.rag_result.retrieved if single.rag_result else []
        )
        assert single_chunks[0].strategy is ChunkStrategy.DOCLING_HYBRID

        class FakeRouter:
            def classify(self, *, question, user, history=None):
                _ = question, user, history
                return RouteOutcome(
                    decision=AdaptiveRouteDecision(
                        route=RouteName.KNOWLEDGE,
                        reason="纯制度问答",
                    ),
                    usage=TokenUsage(
                        prompt_tokens=1,
                        completion_tokens=1,
                        total_tokens=2,
                    ),
                    latency_ms=1.0,
                    calls=1,
                )

        adaptive = run_adaptive(
            "北京住宿标准是多少？",
            deps,
            router=FakeRouter(),  # type: ignore[arg-type]
        )
        assert adaptive.status is AgentStatus.SUCCESS
        assert adaptive.citations[0].source_format == "pdf"
        assert adaptive.knowledge_chunks[0].strategy is ChunkStrategy.DOCLING_HYBRID

        class AgenticLLM(AgentLLM):
            def __init__(self) -> None:
                self.native_calls = 0

            def chat_with_tools(self, messages, tools, **kwargs):
                _ = messages, tools, kwargs
                self.native_calls += 1
                calls = (
                    [
                        ToolCall(
                            id="call-knowledge",
                            name="search_knowledge",
                            arguments={},
                        )
                    ]
                    if self.native_calls == 1
                    else []
                )
                return ToolCallResponse(
                    content="",
                    tool_calls=calls,
                    model="fake-model",
                    usage=TokenUsage(
                        prompt_tokens=2,
                        completion_tokens=1,
                        total_tokens=3,
                    ),
                    latency_ms=1.0,
                    finish_reason="tool_calls" if calls else "stop",
                )

        agentic_deps = AgentDependencies(
            llm_client=AgenticLLM(),  # type: ignore[arg-type]
            rag_pipeline=pipeline,
            db_client=object(),  # type: ignore[arg-type]
            user_context=USER,
            top_k=5,
            current_date=date(2026, 12, 23),
        )
        agentic = run_agentic("北京住宿标准是多少？", agentic_deps)
        assert agentic.status is AgentStatus.SUCCESS
        assert agentic.citations[0].source_format == "pdf"
        assert agentic.knowledge_chunks[0].strategy is ChunkStrategy.DOCLING_HYBRID
    finally:
        client.close()


def test_lazy_rag_loads_multiple_docling_jsonl_and_rejects_missing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "docling_a.jsonl"
    second = tmp_path / "docling_b.jsonl"
    write_jsonl(
        first,
        [
            make_docling_chunk("chk_0000000000000471", "A 北京住宿标准"),
            make_docling_chunk(
                "chk_0000000000000472",
                "B 上海住宿标准",
                section="上海住宿标准",
            ),
        ],
    )
    write_jsonl(
        second,
        [
            make_docling_chunk(
                "chk_0000000000000473",
                "A 杭州住宿标准",
                section="杭州住宿标准",
            )
        ],
    )
    import enterpriseagent.rag.lazy as lazy_module

    monkeypatch.setattr(
        lazy_module.DashScopeEmbedder,
        "from_settings",
        classmethod(lambda cls, client, settings: FakeEmbedder()),
    )
    monkeypatch.setattr(lazy_module, "QdrantVectorStore", lambda settings: object())
    settings = make_settings(knowledge_source="docling")
    lazy = LazyRAGPipeline(
        settings=settings,
        http_client=object(),  # type: ignore[arg-type]
        llm_client=object(),  # type: ignore[arg-type]
        chunk_files={},
        docling_chunk_files=[first, second],
        top_k=3,
        no_reranker=True,
    )
    pipeline = lazy._build()
    hybrid = pipeline.hybrid_retriever
    assert hybrid is not None
    assert hybrid.bm25_by_strategy[ChunkStrategy.DOCLING_HYBRID].document_count == 3

    missing = LazyRAGPipeline(
        settings=settings,
        http_client=object(),  # type: ignore[arg-type]
        llm_client=object(),  # type: ignore[arg-type]
        chunk_files={},
        docling_chunk_files=(),
        top_k=3,
        no_reranker=True,
    )
    with pytest.raises(ValueError, match="缺少 Docling Chunk 文件配置"):
        missing._build()


def test_docling_runtime_config_helpers_preserve_defaults_and_support_verify() -> None:
    assert len(DEFAULT_DOCLING_CHUNK_FILES) == 2
    assert len(VERIFY_DOCLING_CHUNK_FILES) == 6
    assert all(
        "generated" in path.parts for path in VERIFY_DOCLING_CHUNK_FILES
    )
    assert parse_docling_chunk_files("") == DEFAULT_DOCLING_CHUNK_FILES
    parsed = parse_docling_chunk_files(
        "data/document_samples/generated/chunks/docx/HR-003_leave_policy.jsonl,"
        "data/document_samples/generated/chunks/xlsx/HR-001_job_level.jsonl"
    )
    assert [path.name for path in parsed] == [
        "HR-003_leave_policy.jsonl",
        "HR-001_job_level.jsonl",
    ]
    assert parse_document_ids(" FIN-001, HR-003 ") == ("FIN-001", "HR-003")
    assert parse_document_ids("") == ()
    assert VERIFY_DOCUMENT_IDS == (
        "FIN-001",
        "FIN-002",
        "HR-001",
        "HR-003",
        "ADM-005",
    )


def test_docling_collection_name_configurable_with_default_compatibility() -> None:
    default_settings = make_settings(knowledge_source="docling")
    default_store = QdrantVectorStore(default_settings, client=object())  # type: ignore[arg-type]
    assert (
        default_store.collection_name(ChunkStrategy.DOCLING_HYBRID)
        == DOCLING_COLLECTION_NAME
    )
    verify_settings = make_settings(
        knowledge_source="docling",
        docling_collection_name="enterprise_chunks_docling_verify_v1",
    )
    verify_store = QdrantVectorStore(verify_settings, client=object())  # type: ignore[arg-type]
    assert (
        verify_store.collection_name(ChunkStrategy.DOCLING_HYBRID)
        == "enterprise_chunks_docling_verify_v1"
    )


def test_parse_and_bm25_support_source_format_and_file_filters() -> None:
    with pytest.raises(ValueError, match="pdf、docx、xlsx"):
        parse_source_formats("doc")
    assert parse_source_formats(" XLSX, docx ") == ("xlsx", "docx")
    assert parse_source_file_ids(
        "xlsx:data/sample.xlsx:abc, docx:data/sample.docx:def"
    ) == ("xlsx:data/sample.xlsx:abc", "docx:data/sample.docx:def")
    pdf_chunk = make_docling_chunk(
        "chk_0000000000000485",
        "北京住宿标准 550",
        source_format="pdf",
    )
    xlsx_chunk = make_docling_chunk(
        "chk_0000000000000486",
        "北京住宿标准 550",
        source_format="xlsx",
        sheet_name="住宿标准",
        cell_range="A1:E5",
    )
    retriever = BM25Retriever([pdf_chunk, xlsx_chunk])
    xlsx_hits = retriever.search(
        "北京住宿标准",
        Role.EMPLOYEE,
        top_k=10,
        source_formats=["xlsx"],
    )
    assert [hit.chunk.chunk_id for hit in xlsx_hits] == [xlsx_chunk.chunk_id]
    file_hits = retriever.search(
        "北京住宿标准",
        Role.EMPLOYEE,
        top_k=10,
        source_file_ids=[pdf_chunk.source_file_id],
    )
    assert [hit.chunk.chunk_id for hit in file_hits] == [pdf_chunk.chunk_id]


def test_bm25_search_supports_document_scope() -> None:
    retriever = BM25Retriever(
        [
            make_markdown_chunk(
                "chk_0000000000000481",
                "北京住宿标准 550 元",
                document_id="FIN-001",
            ),
            make_markdown_chunk(
                "chk_0000000000000482",
                "请假流程与年假 10 天",
                document_id="HR-003",
            ),
        ]
    )
    hits = retriever.search(
        "北京住宿标准 请假流程",
        Role.EMPLOYEE,
        top_k=10,
        document_ids=["FIN-001"],
    )
    assert [hit.chunk.document_id for hit in hits] == ["FIN-001"]


def test_config_validation_and_missing_docling_index_error(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        make_settings(knowledge_source="invalid")
    settings = make_settings(knowledge_source="docling")
    store, client = setup_store(tmp_path, settings)
    try:
        pipeline = NaiveRAGPipeline(
            settings=settings,
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            store=store,
            llm_client=FakeLLM(),  # type: ignore[arg-type]
        )
        result = pipeline.retrieve(
            "北京住宿标准",
            Role.EMPLOYEE,
            mode="naive",
        )
        assert result.status == "error"
        assert result.error is not None
        assert "Collection" in result.error
    finally:
        client.close()
    with pytest.raises(ValueError, match="没有 active Chunk"):
        BM25Retriever([])
