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
    QdrantIndexError,
    QdrantVectorStore,
    point_id_for,
)
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus


class FakeEmbedder:
    def __init__(self, model: str = "fake-model-v1") -> None:
        self.model = model
        self.batch_size = 10
        self.calls = 0

    def encode(self, texts: list[str], kind: str) -> EmbeddingBatch:
        self.calls += 1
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
