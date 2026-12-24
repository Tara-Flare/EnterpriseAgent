"""P4.2 真实 FastAPI Session Persistence Smoke Server（Fake LLM/RAG，无付费调用）。

启动后使用真实 FastAPI、真实 SessionRepository 和真实 ChatSession/AdaptiveChatSession，
仅把 LLM 与 RAG 替换为确定性 Fake 实现，用于验证跨进程会话恢复。
"""

from __future__ import annotations

import argparse
import threading
from datetime import date
from types import SimpleNamespace
from typing import Any

import httpx
import uvicorn

from enterpriseagent.agent.checkpoint import open_agent_checkpointer
from enterpriseagent.agent.router import AdaptiveRouteDecision, RouteName
from enterpriseagent.agent.session_repository import open_session_repository
from enterpriseagent.agent.verifier import EvidenceVerifierOutput, VerifierVerdict
from enterpriseagent.api.app import create_app
from enterpriseagent.api.service import ApiResources
from enterpriseagent.config import get_settings
from enterpriseagent.rag.schemas import (
    CitationRef,
    GroundedAnswer,
    RAGResult,
    RetrievalResult,
)
from enterpriseagent.schemas.agent import FallbackDecision
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage, ToolCallResponse


def make_chunk() -> Chunk:
    content = "P4 员工北京住宿标准为 500 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000000951",
        document_id="FIN-001",
        title="差旅费用管理制度",
        content=content,
        section="二、住宿标准",
        section_index=1,
        version="2.0",
        effective_date=date(2026, 1, 1),
        status=DocumentStatus.ACTIVE,
        allowed_roles=[Role.EMPLOYEE, Role.MANAGER, Role.ADMIN],
        related_documents=[],
        source_path="data/documents/finance/FIN-001_v2.0.md",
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


def make_citation(chunk: Chunk) -> CitationRef:
    return CitationRef(
        label="C1",
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        section=chunk.section,
        version=chunk.version,
        source_path=chunk.source_path,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
    )


def extract_question(messages: list[Any]) -> str:
    if not messages:
        return ""
    content = str(getattr(messages[-1], "content", "") or "")
    for marker in ("用户请求：", "用户问题："):
        if marker in content:
            return content.split(marker, 1)[1].split("\n", 1)[0].strip()
    return content.strip()[:200]


class FakeSessionLLM:
    def structured_chat(self, messages, response_model, **kwargs):
        _ = kwargs
        usage = TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3)
        if response_model is AdaptiveRouteDecision:
            return SimpleNamespace(
                data=AdaptiveRouteDecision(
                    route=RouteName.KNOWLEDGE,
                    reason="Fake router: knowledge",
                ),
                usage=usage,
            )
        if response_model is EvidenceVerifierOutput:
            return SimpleNamespace(
                data=EvidenceVerifierOutput(
                    verdict=VerifierVerdict.PASS,
                    issues=[],
                    requires_repair=False,
                ),
                usage=usage,
            )
        question = extract_question(messages)
        if response_model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(
                    intent="direct",
                    message=f"Fake回复：{question}",
                ),
                usage=usage,
            )
        if response_model is GroundedAnswer:
            return SimpleNamespace(
                data=GroundedAnswer(
                    answer=f"Fake回复：{question} [C1]",
                    answerable=True,
                    citations=["C1"],
                ),
                usage=usage,
            )
        raise ValueError(f"unsupported response_model: {response_model}")

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        _ = messages, tools, kwargs
        return ToolCallResponse(
            content="",
            tool_calls=[],
            model="fake-model",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            latency_ms=1.0,
            finish_reason="stop",
        )


class FakeSessionRAG:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.chunk = make_chunk()
        self.citation = make_citation(self.chunk)

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        _ = kwargs
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=[self.chunk],
            scores={self.chunk.chunk_id: 0.9},
            retrieval_details={"rerank_status": "not_used"},
            token_usage={"query_embedding": 2},
            token_usage_available={"query_embedding": True},
            latencies_ms={"retrieval_ms": 1.0},
        )

    def answer(self, question, role, **kwargs) -> RAGResult:
        _ = kwargs
        return RAGResult(
            status="success",
            question=question,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            answer=f"Fake制度答案：{question} [C1]",
            retrieved=[self.chunk],
            scores={self.chunk.chunk_id: 0.9},
            citations=[self.citation],
            token_usage={"query_embedding": 2},
            latencies_ms={"retrieval_ms": 1.0, "total_ms": 1.0},
            retrieval_details={"rerank_status": "not_used"},
        )


def build_app() -> Any:
    settings = get_settings()
    resources = ApiResources(
        settings=settings,
        http_client=httpx.Client(),
        llm_client=FakeSessionLLM(),  # type: ignore[arg-type]
        lazy_rag=FakeSessionRAG(settings),  # type: ignore[arg-type]
        rag_init_lock=threading.Lock(),
        checkpointer=open_agent_checkpointer(settings),
        session_repository=open_session_repository(settings),
    )
    return create_app(settings=settings, resources=resources)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P4.2 Session Persistence Smoke API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--log-level", default="info")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    uvicorn.run(
        build_app(),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        workers=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
