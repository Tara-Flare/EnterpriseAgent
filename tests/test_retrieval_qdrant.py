"""Qdrant 轻量索引与权限过滤测试。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from enterpriseagent.config import Settings
from enterpriseagent.rag.retrieval.embedding import EmbeddingBatch
from enterpriseagent.rag.retrieval.qdrant_index import (
    COLLECTION_NAMES,
    DOCLING_COLLECTION_NAME,
    QdrantIndexError,
    QdrantVectorStore,
    point_id_for,
)
from enterpriseagent.schemas.chunk import (
    Chunk,
    ChunkStrategy,
    SourceProvenance,
)
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus


class FakeEmbedder:
    def __init__(self, model: str = "fake-model-v1") -> None:
        self.model = model
        self.batch_size = 10
        self.calls = 0
        self.encoded_texts: list[str] = []

    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        self.calls += 1
        self.encoded_texts.extend(texts)
        rows = []
        for text in texts:
            if "A" in text:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "B" in text:
                rows.append([0.0, 1.0, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0, 0.0])
        return EmbeddingBatch(
            matrix=np.asarray(rows, dtype=np.float32),
            tokens=len(texts),
            latency_ms=0.0,
        )


def settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
    )


def make_chunk(
    chunk_id: str,
    content: str,
    *,
    roles: list[Role] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    document_id: str = "HR-001",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        title="测试制度",
        content=content,
        section="一、总则",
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


def setup_store(tmp_path: Path) -> tuple[QdrantVectorStore, QdrantClient]:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    store = QdrantVectorStore(settings(), client=client)
    return store, client


def make_docling_chunk(
    chunk_id: str,
    content: str,
    *,
    source_format: str = "pdf",
    page_no: int = 1,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="FIN-001",
        title="差旅费用管理制度",
        content=content,
        section="二、住宿标准",
        section_index=1,
        version="2.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=["HR-001"],
        source_path="data/document_samples/source/FIN-001_travel_policy.pdf",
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
        source_file_id=f"{source_format}:samples/{chunk_id}.{source_format}:hash",
        source_content_hash="a" * 64,
        source_content_hash_basis="source_file",
        source_item_refs=["#/texts/4", "#/tables/0"],
        provenance=[
            SourceProvenance(
                item_ref="#/tables/0",
                item_label="table",
                provenance_scope="table_item",
                page_no=page_no,
                bbox=[61.6, 627.0, 545.2, 516.2],
                bbox_unit="pdf_points",
                coord_origin="BOTTOMLEFT",
                charspan=[0, 0],
            )
        ],
        page_numbers=[page_no],
        headings=["二、住宿标准"],
        captions=[],
        table_context_refs=["#/texts/4"],
        contextualized_text=f"差旅费用管理制度\n二、住宿标准\n{content}",
        tokenizer_name="fake-tokenizer",
        tokenizer_class="FakeTokenizer",
        tokenizer_approximation=True,
        token_budget=512,
        token_count=len(content),
        raw_token_count=len(content),
        sample_identity="simulated-enterprise-sample",
        location_basis="chunk_local",
    )


def test_build_is_idempotent_and_preserves_payload(tmp_path: Path) -> None:
    chunks = [
        make_chunk("chk_0000000000000001", "A 制度"),
        make_chunk("chk_0000000000000002", "B 制度", document_id="HR-002"),
    ]
    store, client = setup_store(tmp_path)
    try:
        embedder = FakeEmbedder()
        first = store.build(chunks, ChunkStrategy.MARKDOWN_STRUCTURE, embedder)
        second = store.build(chunks, ChunkStrategy.MARKDOWN_STRUCTURE, FakeEmbedder())
        assert first.reused is False
        assert second.reused is True
        assert store.count(ChunkStrategy.MARKDOWN_STRUCTURE) == 2
        assert embedder.calls == 1

        points = client.scroll(
            store.collection_name(ChunkStrategy.MARKDOWN_STRUCTURE),
            limit=10,
            with_payload=True,
        )[0]
        payload = next(point.payload for point in points if point.payload["chunk_id"].endswith("1"))
        assert payload["embedding_model"] == "fake-model-v1"
        assert payload["document_id"] == "HR-001"
        assert payload["section"] == "一、总则"
        assert payload["allowed_roles"] == ["employee", "manager", "admin"]
        assert payload["source_path"].endswith("HR-001_v1.0.md")
    finally:
        client.close()


def test_index_payload_normalizes_absolute_source_path_to_project_relative(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    absolute_source = str(
        project_root / "data/documents/hr/HR-001_v1.0.md"
    )
    chunk = make_chunk(
        "chk_0000000000000003",
        "相对路径测试",
    ).model_copy(update={"source_path": absolute_source})
    store, client = setup_store(tmp_path)
    try:
        store.build([chunk], ChunkStrategy.MARKDOWN_STRUCTURE, FakeEmbedder())
        points = client.scroll(
            store.collection_name(ChunkStrategy.MARKDOWN_STRUCTURE),
            limit=10,
            with_payload=True,
        )[0]
        payload = points[0].payload
        assert payload["source_path"] == "data/documents/hr/HR-001_v1.0.md"
    finally:
        client.close()


def test_point_id_is_deterministic() -> None:
    assert point_id_for("chk_0000000000000001") == point_id_for(
        "chk_0000000000000001"
    )
    assert point_id_for("chk_0000000000000001") != point_id_for(
        "chk_0000000000000002"
    )


def test_search_filters_active_and_role_before_topk(tmp_path: Path) -> None:
    chunks = [
        make_chunk("chk_0000000000000011", "A 公共制度"),
        make_chunk(
            "chk_0000000000000012",
            "B 管理专用制度",
            roles=[Role.MANAGER, Role.ADMIN],
        ),
        make_chunk(
            "chk_0000000000000013",
            "A 已过期制度",
            status=DocumentStatus.EXPIRED,
        ),
    ]
    store, client = setup_store(tmp_path)
    try:
        store.build(chunks, ChunkStrategy.FIXED_SIZE, FakeEmbedder())
        employee_hits = store.search(
            ChunkStrategy.FIXED_SIZE,
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            Role.EMPLOYEE,
            top_k=10,
        )
        manager_hits = store.search(
            ChunkStrategy.FIXED_SIZE,
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            Role.MANAGER,
            top_k=10,
        )
        assert [hit.chunk.content for hit in employee_hits] == ["A 公共制度"]
        assert [hit.chunk.content for hit in manager_hits] == [
            "A 公共制度",
            "B 管理专用制度",
        ]
        assert all(hit.chunk.status == DocumentStatus.ACTIVE for hit in manager_hits)
    finally:
        client.close()


def test_model_mismatch_and_id_mismatch_are_rejected(tmp_path: Path) -> None:
    chunks = [make_chunk("chk_0000000000000021", "A 制度")]
    store, client = setup_store(tmp_path)
    try:
        store.build(chunks, ChunkStrategy.FIXED_SIZE, FakeEmbedder("model-a"))
        with pytest.raises(QdrantIndexError, match="其他 Embedding 模型"):
            store.build(chunks, ChunkStrategy.FIXED_SIZE, FakeEmbedder("model-b"))
        with pytest.raises(QdrantIndexError, match="Chunk ID 集合"):
            store.build(
                [make_chunk("chk_0000000000000022", "A 新制度")],
                ChunkStrategy.FIXED_SIZE,
                FakeEmbedder("model-a"),
            )
    finally:
        client.close()


def test_recreate_only_rebuilds_target_collection(tmp_path: Path) -> None:
    store, client = setup_store(tmp_path)
    try:
        store.build(
            [make_chunk("chk_0000000000000031", "A 制度")],
            ChunkStrategy.FIXED_SIZE,
            FakeEmbedder(),
        )
        result = store.build(
            [make_chunk("chk_0000000000000032", "B 制度")],
            ChunkStrategy.FIXED_SIZE,
            FakeEmbedder(),
            recreate=True,
        )
        assert result.reused is False
        assert store.count(ChunkStrategy.FIXED_SIZE) == 1
        assert store.count(ChunkStrategy.MARKDOWN_STRUCTURE) == 0
    finally:
        client.close()


def test_unknown_role_is_rejected(tmp_path: Path) -> None:
    store, client = setup_store(tmp_path)
    try:
        with pytest.raises(ValueError):
            store.search(
                ChunkStrategy.FIXED_SIZE,
                np.ones(4, dtype=np.float32),
                "guest",
            )
    finally:
        client.close()


def test_docling_collection_name_is_separate_from_collection_names() -> None:
    assert ChunkStrategy.DOCLING_HYBRID not in COLLECTION_NAMES
    assert DOCLING_COLLECTION_NAME not in COLLECTION_NAMES.values()
    assert DOCLING_COLLECTION_NAME == "enterprise_chunks_docling_v1"


def test_search_filters_source_format_and_file_id_before_topk(tmp_path: Path) -> None:
    scoped_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        retrieval_source_formats="xlsx",
        retrieval_source_file_ids="xlsx:samples/fin.xlsx:hash",
    )
    client = QdrantClient(path=str(tmp_path / "source_scope_qdrant"))
    store = QdrantVectorStore(scoped_settings, client=client)
    try:
        chunks = [
            make_docling_chunk(
                "chk_0000000000000093",
                "A 北京住宿标准",
                source_format="pdf",
            ),
            make_docling_chunk(
                "chk_0000000000000094",
                "A 北京住宿标准",
                source_format="xlsx",
            ),
        ]
        # 将 xlsx chunk 的 source_file_id 调整为过滤目标。
        chunks[1] = chunks[1].model_copy(
            update={"source_file_id": "xlsx:samples/fin.xlsx:hash"}
        )
        store.build_docling(chunks, FakeEmbedder())
        hits = store.search(
            ChunkStrategy.DOCLING_HYBRID,
            np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
            Role.EMPLOYEE,
            top_k=10,
        )
        assert [hit.chunk.chunk_id for hit in hits] == ["chk_0000000000000094"]
    finally:
        client.close()


def test_search_filters_document_scope_before_topk(tmp_path: Path) -> None:
    scoped_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        retrieval_document_ids="FIN-001",
    )
    client = QdrantClient(path=str(tmp_path / "scoped_qdrant"))
    store = QdrantVectorStore(scoped_settings, client=client)
    try:
        chunks = [
            make_chunk("chk_0000000000000091", "A 北京住宿标准", document_id="FIN-001"),
            make_chunk("chk_0000000000000092", "A 其他制度内容", document_id="HR-003"),
        ]
        store.build(chunks, ChunkStrategy.MARKDOWN_STRUCTURE, FakeEmbedder())
        hits = store.search(
            ChunkStrategy.MARKDOWN_STRUCTURE,
            np.array([1.0, 0.0, 0.0, 0.0], dtype="float32"),
            Role.EMPLOYEE,
            top_k=10,
        )
        assert [hit.chunk.document_id for hit in hits] == ["FIN-001"]
    finally:
        client.close()


def test_build_docling_writes_independent_collection_and_preserves_payload(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        chunks = [
            make_docling_chunk("chk_0000000000000101", "A 住宿标准"),
            make_docling_chunk("chk_0000000000000102", "B 审批流程", page_no=2),
        ]
        embedder = FakeEmbedder()
        result = store.build_docling(chunks, embedder)

        assert result.collection_name == DOCLING_COLLECTION_NAME
        assert result.count == 2
        assert result.reused is False
        assert result.embedding_model == "fake-model-v1"
        assert embedder.calls == 1

        collection_names = {
            item.name for item in client.get_collections().collections
        }
        assert DOCLING_COLLECTION_NAME in collection_names
        assert "enterprise_chunks_fixed_v1" not in collection_names
        assert "enterprise_chunks_markdown_v1" not in collection_names

        points = client.scroll(
            DOCLING_COLLECTION_NAME,
            limit=10,
            with_payload=True,
        )[0]
        assert len(points) == 2
        point_by_id = {str(point.id): point for point in points}
        assert point_id_for("chk_0000000000000101") in point_by_id
        payload = point_by_id[point_id_for("chk_0000000000000101")].payload
        assert payload["chunk_id"] == "chk_0000000000000101"
        assert payload["strategy"] == "docling_hybrid"
        assert payload["source_format"] == "pdf"
        assert payload["source_file_id"].startswith("pdf:samples/")
        assert payload["provenance"][0]["item_ref"] == "#/tables/0"
        assert payload["provenance"][0]["provenance_scope"] == "table_item"
        assert payload["provenance"][0]["page_no"] == 1
        assert payload["provenance"][0]["bbox_unit"] == "pdf_points"
        assert payload["page_numbers"] == [1]
        assert payload["headings"] == ["二、住宿标准"]
        assert payload["table_context_refs"] == ["#/texts/4"]
        assert payload["contextualized_text"].endswith("A 住宿标准")
        assert payload["tokenizer_name"] == "fake-tokenizer"
        assert payload["token_budget"] == 512
        assert payload["token_count"] == len("A 住宿标准")
        assert payload["embedding_model"] == "fake-model-v1"
    finally:
        client.close()


def test_build_docling_reuses_collection_without_reembedding(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        chunks = [
            make_docling_chunk("chk_0000000000000111", "A 住宿标准"),
            make_docling_chunk("chk_0000000000000112", "B 审批流程"),
        ]
        first_embedder = FakeEmbedder()
        first = store.build_docling(chunks, first_embedder)
        second_embedder = FakeEmbedder()
        second = store.build_docling(chunks, second_embedder)

        assert first.reused is False
        assert second.reused is True
        assert first_embedder.calls == 1
        assert second_embedder.calls == 0
        assert client.count(DOCLING_COLLECTION_NAME, exact=True).count == 2
    finally:
        client.close()


def test_build_docling_rejects_model_and_chunk_id_mismatch(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        chunks = [make_docling_chunk("chk_0000000000000121", "A 住宿标准")]
        store.build_docling(chunks, FakeEmbedder("model-a"))
        with pytest.raises(QdrantIndexError, match="其他 Embedding 模型"):
            store.build_docling(chunks, FakeEmbedder("model-b"))
        with pytest.raises(QdrantIndexError, match="Chunk ID 集合"):
            store.build_docling(
                [make_docling_chunk("chk_0000000000000122", "A 新制度")],
                FakeEmbedder("model-a"),
            )
    finally:
        client.close()


def test_build_docling_recreate_only_rebuilds_docling_collection(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        fixed_chunks = [make_chunk("chk_0000000000000131", "A 制度")]
        markdown_chunks = [
            make_chunk("chk_0000000000000132", "B 制度", document_id="HR-002")
        ]
        store.build(fixed_chunks, ChunkStrategy.FIXED_SIZE, FakeEmbedder())
        store.build(
            markdown_chunks,
            ChunkStrategy.MARKDOWN_STRUCTURE,
            FakeEmbedder(),
        )
        old_docling = [make_docling_chunk("chk_0000000000000133", "A 旧住宿标准")]
        store.build_docling(old_docling, FakeEmbedder())

        new_docling = [make_docling_chunk("chk_0000000000000134", "B 新住宿标准")]
        result = store.build_docling(
            new_docling,
            FakeEmbedder(),
            recreate=True,
        )

        assert result.reused is False
        assert result.count == 1
        docling_points = client.scroll(
            DOCLING_COLLECTION_NAME,
            limit=10,
            with_payload=True,
        )[0]
        assert [str(point.id) for point in docling_points] == [
            point_id_for("chk_0000000000000134")
        ]
        assert store.count(ChunkStrategy.FIXED_SIZE) == 1
        assert store.count(ChunkStrategy.MARKDOWN_STRUCTURE) == 1
        fixed_points = client.scroll(
            store.collection_name(ChunkStrategy.FIXED_SIZE),
            limit=10,
            with_payload=True,
        )[0]
        markdown_points = client.scroll(
            store.collection_name(ChunkStrategy.MARKDOWN_STRUCTURE),
            limit=10,
            with_payload=True,
        )[0]
        assert [str(point.id) for point in fixed_points] == [
            point_id_for("chk_0000000000000131")
        ]
        assert [str(point.id) for point in markdown_points] == [
            point_id_for("chk_0000000000000132")
        ]
    finally:
        client.close()


def test_build_docling_rejects_wrong_strategy_empty_and_duplicate(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        with pytest.raises(ValueError, match="DOCLING_HYBRID"):
            store.build_docling(
                [make_chunk("chk_0000000000000141", "A 制度")],
                FakeEmbedder(),
            )
        with pytest.raises(ValueError, match="DOCLING_HYBRID"):
            store.build_docling(
                [
                    make_chunk(
                        "chk_0000000000000142",
                        "A 制度",
                    ).model_copy(update={"strategy": ChunkStrategy.FIXED_SIZE})
                ],
                FakeEmbedder(),
            )
        with pytest.raises(ValueError, match="Chunk 列表不能为空"):
            store.build_docling([], FakeEmbedder())
        with pytest.raises(ValueError, match="Chunk ID 不能重复"):
            store.build_docling(
                [
                    make_docling_chunk("chk_0000000000000143", "A 制度"),
                    make_docling_chunk("chk_0000000000000143", "B 制度"),
                ],
                FakeEmbedder(),
            )
        assert client.get_collections().collections == []
    finally:
        client.close()


def test_build_docling_embeds_contextualized_text_and_preserves_payload(
    tmp_path: Path,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        chunk = make_docling_chunk(
            "chk_0000000000000151",
            "A 原始正文",
        ).model_copy(
            update={
                "contextualized_text": "B 差旅费用管理制度\n二、住宿标准\nA 原始正文",
            }
        )
        original_content = chunk.content
        original_contextualized = chunk.contextualized_text
        embedder = FakeEmbedder()

        result = store.build_docling([chunk], embedder)

        assert result.reused is False
        assert embedder.calls == 1
        assert embedder.encoded_texts == [original_contextualized]
        assert chunk.content == original_content
        assert chunk.contextualized_text == original_contextualized

        points = client.scroll(
            DOCLING_COLLECTION_NAME,
            limit=10,
            with_payload=True,
        )[0]
        assert len(points) == 1
        payload = points[0].payload
        assert payload["content"] == "A 原始正文"
        assert payload["contextualized_text"] == original_contextualized
        assert payload["chunk_id"] == "chk_0000000000000151"
    finally:
        client.close()


def test_build_fixed_and_markdown_embed_content_only(tmp_path: Path) -> None:
    store, client = setup_store(tmp_path)
    try:
        fixed_embedder = FakeEmbedder()
        store.build(
            [make_chunk("chk_0000000000000161", "A Fixed 正文")],
            ChunkStrategy.FIXED_SIZE,
            fixed_embedder,
        )
        assert fixed_embedder.encoded_texts == ["A Fixed 正文"]

        markdown_chunk = make_chunk(
            "chk_0000000000000162",
            "A Markdown 正文",
        ).model_copy(update={"contextualized_text": "B 不应进入 Embedding"})
        markdown_embedder = FakeEmbedder()
        store.build(
            [markdown_chunk],
            ChunkStrategy.MARKDOWN_STRUCTURE,
            markdown_embedder,
        )
        assert markdown_embedder.encoded_texts == ["A Markdown 正文"]
        points = client.scroll(
            store.collection_name(ChunkStrategy.MARKDOWN_STRUCTURE),
            limit=10,
            with_payload=True,
        )[0]
        payload = points[0].payload
        assert payload["content"] == "A Markdown 正文"
        assert "contextualized_text" not in payload
    finally:
        client.close()


@pytest.mark.parametrize("empty_value", [None, "", "   \n\t  "])
def test_build_docling_falls_back_to_content_when_contextualized_empty(
    tmp_path: Path,
    empty_value: str | None,
) -> None:
    store, client = setup_store(tmp_path)
    try:
        chunk = make_docling_chunk(
            "chk_0000000000000171",
            "A 回退正文",
        ).model_copy(update={"contextualized_text": empty_value})
        embedder = FakeEmbedder()

        store.build_docling([chunk], embedder)

        assert embedder.encoded_texts == ["A 回退正文"]
        assert chunk.content == "A 回退正文"
        assert chunk.contextualized_text == empty_value
        points = client.scroll(
            DOCLING_COLLECTION_NAME,
            limit=10,
            with_payload=True,
        )[0]
        payload = points[0].payload
        assert payload["content"] == "A 回退正文"
        assert payload["contextualized_text"] == empty_value
    finally:
        client.close()
