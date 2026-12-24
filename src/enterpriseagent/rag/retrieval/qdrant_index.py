"""Qdrant 向量存储与 Dense Retrieval。

参考 Knowledge Copilot retrieval/qdrant_index.py，但不复用其复杂 Collection
版本管理、sidecar 和向量缓存。Fixed/Markdown 使用固定 Collection，Docling
Hybrid Chunk 使用独立 Collection；基于 chunk_id 的 UUID5 实现幂等 upsert，
并在查询阶段进行状态与角色过滤。
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from enterpriseagent.config import Settings
from enterpriseagent.rag.ingestion.paths import portable_source_path
from enterpriseagent.rag.knowledge_sources import (
    parse_document_ids,
    parse_source_file_ids,
    parse_source_formats,
)
from enterpriseagent.rag.retrieval.embedding import DashScopeEmbedder, normalize
from enterpriseagent.request_control import RequestControl
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus

logger = logging.getLogger(__name__)

COLLECTION_NAMES = {
    ChunkStrategy.FIXED_SIZE: "enterprise_chunks_fixed_v1",
    ChunkStrategy.MARKDOWN_STRUCTURE: "enterprise_chunks_markdown_v1",
}
DOCLING_COLLECTION_NAME = "enterprise_chunks_docling_v1"
POINT_NAMESPACE = uuid.UUID("3f20a3c6-8f6f-4b4d-9d4e-4d9c8a7b2e11")
DISTANCE = "cosine"


class QdrantIndexError(RuntimeError):
    """Qdrant 索引缺失、冲突或响应异常。"""


@dataclass(frozen=True)
class IndexBuildResult:
    collection_name: str
    count: int
    reused: bool
    embedding_model: str


@dataclass(frozen=True)
class DenseHit:
    chunk: Chunk
    score: float


def point_id_for(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def _chunk_payload(chunk: Chunk, embedding_model: str) -> dict[str, Any]:
    payload = chunk.model_dump(mode="json")
    source_path = payload.get("source_path")
    if isinstance(source_path, str) and source_path:
        payload["source_path"] = portable_source_path(source_path)
    payload["embedding_model"] = embedding_model
    return payload


def _chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    data = dict(payload)
    data.pop("embedding_model", None)
    return Chunk.model_validate(data)


class QdrantVectorStore:
    """轻量 Qdrant Server 封装，仅服务当前 Chunk Dense Retrieval。"""

    def __init__(
        self,
        settings: Settings,
        *,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._closed = False
        if client is not None:
            self.client = client
        else:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key is not None
                else None
            )
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=api_key,
                timeout=settings.qdrant_timeout,
                check_compatibility=False,
            )

    @property
    def closed(self) -> bool:
        """是否已执行关闭；外部注入客户端也会标记为已关闭但不代为释放。"""

        return self._closed

    def close(self) -> None:
        """关闭内部创建的 Qdrant 客户端；外部注入客户端由调用方负责释放。"""

        if self._closed:
            return
        self._closed = True
        if not self._owns_client:
            logger.debug("QdrantVectorStore 使用外部注入客户端，跳过关闭")
            return
        close = getattr(self.client, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception as error:  # noqa: BLE001 - 关闭失败不得阻止其他资源释放
            logger.warning(
                "Qdrant 客户端关闭失败 category=%s",
                type(error).__name__,
            )
        else:
            logger.debug("Qdrant 客户端已关闭")

    def collection_name(self, strategy: ChunkStrategy | str) -> str:
        resolved = ChunkStrategy(strategy)
        if resolved == ChunkStrategy.DOCLING_HYBRID:
            configured = getattr(self.settings, "docling_collection_name", None)
            if isinstance(configured, str) and configured.strip():
                return configured.strip()
            return DOCLING_COLLECTION_NAME
        return COLLECTION_NAMES[resolved]

    def _collection_exists(self, name: str) -> bool:
        return name in {
            item.name for item in self.client.get_collections().collections
        }

    def _collection_shape(self, name: str) -> tuple[int, str]:
        info = self.client.get_collection(name)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        distance = getattr(vectors, "distance", None)
        if size is None or distance is None:
            raise QdrantIndexError(f"Collection {name} 不是单向量配置")
        distance_text = str(getattr(distance, "value", distance)).lower()
        return int(size), distance_text

    def _create_collection(self, name: str) -> None:
        self.client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(
                size=self.settings.embedding_dimension,
                distance=qm.Distance.COSINE,
            ),
        )
        for field_name in ("allowed_roles", "status"):
            self.client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=qm.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    def _scroll_all(self, name: str) -> list[Any]:
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                break
        return points

    def _validate_existing(
        self,
        name: str,
        chunks: list[Chunk],
        embedding_model: str,
    ) -> str:
        size, distance = self._collection_shape(name)
        if size != self.settings.embedding_dimension or distance != DISTANCE:
            raise QdrantIndexError(
                f"Collection {name} 配置为 {size} 维/{distance}，"
                f"期望 {self.settings.embedding_dimension} 维/{DISTANCE}"
            )
        points = self._scroll_all(name)
        if not points:
            return "empty"
        expected_ids = {point_id_for(chunk.chunk_id) for chunk in chunks}
        actual_ids = {str(point.id) for point in points}
        if actual_ids != expected_ids:
            raise QdrantIndexError(
                f"Collection {name} 的 Chunk ID 集合与源数据不一致；"
                "请确认源数据或使用 --recreate 显式重建"
            )
        models = {
            point.payload.get("embedding_model")
            for point in points
            if point.payload
        }
        if models != {embedding_model}:
            raise QdrantIndexError(
                f"Collection {name} 包含其他 Embedding 模型的向量：{sorted(models)}；"
                "禁止混用，使用 --recreate 显式重建"
            )
        return "reusable"

    @staticmethod
    def _validate_chunks(chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Chunk 列表不能为空")
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk ID 不能重复")

    @staticmethod
    def _embedding_text(
        chunk: Chunk,
        *,
        use_contextualized_text: bool,
    ) -> str:
        if use_contextualized_text:
            contextualized = chunk.contextualized_text
            if contextualized is not None and contextualized.strip():
                return contextualized
        return chunk.content

    def _build_collection(
        self,
        name: str,
        chunks: list[Chunk],
        embedder: DashScopeEmbedder,
        *,
        recreate: bool = False,
        batch_size: int | None = None,
        use_contextualized_text: bool = False,
    ) -> IndexBuildResult:
        if recreate and self._collection_exists(name):
            self.client.delete_collection(name)
        exists = self._collection_exists(name)
        if exists:
            status = self._validate_existing(name, chunks, embedder.model)
            if status == "reusable":
                return IndexBuildResult(
                    collection_name=name,
                    count=len(chunks),
                    reused=True,
                    embedding_model=embedder.model,
                )
        else:
            self._create_collection(name)

        texts = [
            self._embedding_text(
                chunk,
                use_contextualized_text=use_contextualized_text,
            )
            for chunk in chunks
        ]
        vectors: list[np.ndarray] = []
        effective_batch = batch_size or self.settings.embedding_batch_size
        if not 1 <= effective_batch <= embedder.batch_size:
            raise ValueError("batch_size 必须在 1 到 Embedder batch_size 之间")
        for start in range(0, len(texts), effective_batch):
            batch = texts[start:start + effective_batch]
            vectors.append(embedder.encode(batch, "document").matrix)
        matrix = np.concatenate(vectors, axis=0)

        upsert_batch = 128
        for start in range(0, len(chunks), upsert_batch):
            stop = start + upsert_batch
            points = [
                qm.PointStruct(
                    id=point_id_for(chunk.chunk_id),
                    vector=matrix[index].tolist(),
                    payload=_chunk_payload(chunk, embedder.model),
                )
                for index, chunk in enumerate(chunks[start:stop], start=start)
            ]
            self.client.upsert(
                collection_name=name,
                points=points,
                wait=True,
            )

        status = self._validate_existing(name, chunks, embedder.model)
        if status != "reusable":
            raise QdrantIndexError(f"Collection {name} 写入后一致性校验失败")
        return IndexBuildResult(
            collection_name=name,
            count=len(chunks),
            reused=False,
            embedding_model=embedder.model,
        )

    def build(
        self,
        chunks: list[Chunk],
        strategy: ChunkStrategy | str,
        embedder: DashScopeEmbedder,
        *,
        recreate: bool = False,
        batch_size: int | None = None,
    ) -> IndexBuildResult:
        """构建或复用 Fixed/Markdown 索引。默认不删除 Collection。"""

        self._validate_chunks(chunks)
        name = self.collection_name(strategy)
        return self._build_collection(
            name,
            chunks,
            embedder,
            recreate=recreate,
            batch_size=batch_size,
        )

    def build_docling(
        self,
        chunks: list[Chunk],
        embedder: DashScopeEmbedder,
        *,
        recreate: bool = False,
        batch_size: int | None = None,
    ) -> IndexBuildResult:
        """构建或复用独立 Docling Hybrid Chunk Collection。默认不删除 Collection。"""

        self._validate_chunks(chunks)
        if any(chunk.strategy != ChunkStrategy.DOCLING_HYBRID for chunk in chunks):
            raise ValueError("Docling 入库只接受 ChunkStrategy.DOCLING_HYBRID")
        return self._build_collection(
            self.collection_name(ChunkStrategy.DOCLING_HYBRID),
            chunks,
            embedder,
            recreate=recreate,
            batch_size=batch_size,
            use_contextualized_text=True,
        )

    def search(
        self,
        strategy: ChunkStrategy | str,
        query_vector: np.ndarray,
        user_role: Role | str,
        *,
        top_k: int | None = None,
        request_control: RequestControl | None = None,
    ) -> list[DenseHit]:
        """先按 active + 角色过滤，再执行 Top-K Dense Search。"""

        if request_control is not None:
            request_control.check()
        role = Role(user_role)
        limit = top_k if top_k is not None else self.settings.dense_top_k
        if limit < 1:
            raise ValueError("top_k 必须大于 0")
        name = self.collection_name(strategy)
        if not self._collection_exists(name):
            raise QdrantIndexError(f"Collection {name} 不存在，请先构建索引")
        if request_control is not None:
            request_control.check()
        vector = normalize(
            np.asarray(query_vector, dtype=np.float32)[None, :],
            1,
            self.settings.embedding_dimension,
        )[0]
        must_conditions = [
            qm.FieldCondition(
                key="status",
                match=qm.MatchValue(value=DocumentStatus.ACTIVE.value),
            ),
            qm.FieldCondition(
                key="allowed_roles",
                match=qm.MatchAny(any=[role.value]),
            ),
        ]
        document_ids = parse_document_ids(
            getattr(self.settings, "retrieval_document_ids", "")
        )
        if document_ids:
            must_conditions.append(
                qm.FieldCondition(
                    key="document_id",
                    match=qm.MatchAny(any=list(document_ids)),
                )
            )
        source_formats = parse_source_formats(
            getattr(self.settings, "retrieval_source_formats", "")
        )
        if source_formats:
            must_conditions.append(
                qm.FieldCondition(
                    key="source_format",
                    match=qm.MatchAny(any=list(source_formats)),
                )
            )
        source_file_ids = parse_source_file_ids(
            getattr(self.settings, "retrieval_source_file_ids", "")
        )
        if source_file_ids:
            must_conditions.append(
                qm.FieldCondition(
                    key="source_file_id",
                    match=qm.MatchAny(any=list(source_file_ids)),
                )
            )
        query_filter = qm.Filter(must=must_conditions)
        query_kwargs: dict[str, Any] = {
            "collection_name": name,
            "query": vector.tolist(),
            "query_filter": query_filter,
            "limit": limit,
            "with_payload": True,
            "with_vectors": False,
        }
        if request_control is not None:
            timeout = request_control.timeout_for(self.settings.qdrant_timeout)
            query_kwargs["timeout"] = max(1, math.ceil(timeout))
        response = self.client.query_points(**query_kwargs)
        if request_control is not None:
            request_control.check()
        hits: list[DenseHit] = []
        for point in response.points:
            payload = point.payload or {}
            try:
                chunk = _chunk_from_payload(payload)
            except Exception as error:
                raise QdrantIndexError("Qdrant payload 无法还原为 Chunk") from error
            if (
                chunk.status != DocumentStatus.ACTIVE
                or role not in chunk.allowed_roles
            ):
                continue
            hits.append(DenseHit(chunk=chunk, score=float(point.score)))
        return hits

    def count(self, strategy: ChunkStrategy | str) -> int:
        name = self.collection_name(strategy)
        if not self._collection_exists(name):
            return 0
        return int(self.client.count(name, exact=True).count)
