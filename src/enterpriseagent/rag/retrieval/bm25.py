"""中文 BM25 检索。

参考 Knowledge Copilot retrieval/bm25.py 的 BM25L 与确定性排序思路；
将分词替换为 jieba，并在 Top-K 之前按 allowed_roles 过滤。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import jieba
import numpy as np
from rank_bm25 import BM25L

from enterpriseagent.schemas.chunk import Chunk
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus

TOKENIZER_VERSION = "jieba-search-v1"
_SEGMENT_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u4e00-\u9fff]+"
)


def tokenize(text: str) -> list[str]:
    """NFKC + casefold 后用 jieba 处理中文，保留英文、数字和编号。"""

    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens: list[str] = []
    for match in _SEGMENT_PATTERN.finditer(normalized):
        segment = match.group(0)
        if segment[0].isascii():
            tokens.append(segment)
        else:
            tokens.extend(
                token.strip()
                for token in jieba.lcut_for_search(segment)
                if token.strip()
            )
    return tokens


def build_document_text(chunk: Chunk) -> str:
    section = chunk.section or ""
    return f"{chunk.title}\n{section}\n{chunk.content}"


@dataclass(frozen=True)
class BM25Hit:
    chunk: Chunk
    score: float


class BM25Retriever:
    """基于内存 BM25L 的中文 Chunk 检索。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("BM25 k1 必须大于 0")
        if not 0 <= b <= 1:
            raise ValueError("BM25 b 必须在 0 到 1 之间")

        active = [
            chunk
            for chunk in chunks
            if chunk.status == DocumentStatus.ACTIVE
        ]
        unique: dict[str, Chunk] = {}
        for chunk in active:
            unique.setdefault(chunk.chunk_id, chunk)
        if not unique:
            raise ValueError("BM25 索引没有 active Chunk")

        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer_version = TOKENIZER_VERSION
        self._chunks = list(unique.values())
        self._tokenized = [tokenize(build_document_text(chunk)) for chunk in self._chunks]
        if not any(self._tokenized):
            raise ValueError("BM25 索引没有有效词项")
        self._bm25 = BM25L(self._tokenized, k1=self.k1, b=self.b)
        self._vocabulary = {
            token for document in self._tokenized for token in document
        }

    @property
    def document_count(self) -> int:
        return len(self._chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocabulary)

    def info(self) -> dict[str, object]:
        return {
            "document_count": self.document_count,
            "vocabulary_size": self.vocabulary_size,
            "k1": self.k1,
            "b": self.b,
            "tokenizer": self.tokenizer_version,
            "index": "rank-bm25 BM25L",
        }

    def search(
        self,
        question: str,
        role: Role | str,
        top_k: int = 10,
    ) -> list[BM25Hit]:
        """先按角色掩码，再取正分 Top-K；零分结果不作为证据。"""

        if not question.strip():
            raise ValueError("BM25 查询不能为空")
        if top_k < 1:
            raise ValueError("top_k 必须大于 0")
        user_role = Role(role)
        query_tokens = tokenize(question)
        if not query_tokens:
            return []
        scores = np.asarray(
            self._bm25.get_scores(query_tokens),
            dtype=np.float64,
        )
        if scores.shape != (self.document_count,) or not np.isfinite(scores).all():
            raise RuntimeError("BM25 产生非法分数")
        candidates = [
            index
            for index, chunk in enumerate(self._chunks)
            if user_role in chunk.allowed_roles
            and chunk.status == DocumentStatus.ACTIVE
            and scores[index] > 0
        ]
        candidates.sort(
            key=lambda index: (-float(scores[index]), self._chunks[index].chunk_id)
        )
        return [
            BM25Hit(chunk=self._chunks[index], score=float(scores[index]))
            for index in candidates[:top_k]
        ]
