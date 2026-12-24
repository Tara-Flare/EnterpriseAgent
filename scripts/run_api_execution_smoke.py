"""P4.3 Execution Persistence / Recovery / HITL Smoke Server（Fake LLM/RAG/业务工具）。

支持通过环境变量 EA_SMOKE_FAIL_NODE 在首次进入指定节点时注入一次可恢复异常。
"""

from __future__ import annotations

import argparse
import os
import threading
from datetime import date
from types import SimpleNamespace
from typing import Any

import httpx
import uvicorn

import enterpriseagent.agent.agentic as agentic_module
from enterpriseagent.agent.checkpoint import open_agent_checkpointer
from enterpriseagent.agent.execution_repository import open_execution_repository
from enterpriseagent.agent.session_repository import open_session_repository
from enterpriseagent.api.app import create_app
from enterpriseagent.api.service import ApiResources
from enterpriseagent.config import get_settings
from enterpriseagent.rag.schemas import (
    CitationRef,
    GroundedAnswer,
    RAGResult,
    RetrievalResult,
)
from enterpriseagent.schemas.agent import FallbackDecision, ToolName
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import (
    ChatRole,
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)


def make_chunk() -> Chunk:
    content = "报销审批记录与住宿标准说明。"
    return Chunk(
        chunk_id="chk_0000000000000991",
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


class FakeExecutionSmokeLLM:
    def __init__(self) -> None:
        self.native_count = 0
        self.structured_count = 0

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        _ = tools, kwargs
        self.native_count += 1
        has_assistant_tool_calls = any(
            getattr(message, "role", None) == ChatRole.ASSISTANT
            and bool(getattr(message, "tool_calls", None))
            for message in messages
        )
        calls = (
            []
            if has_assistant_tool_calls
            else [
                ToolCall(
                    id="c1",
                    name=ToolName.GET_APPROVAL_STATUS.value,
                    arguments={"expense_id": "EXP-0011"},
                )
            ]
        )
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, response_model, **kwargs):
        _ = messages, kwargs
        usage = TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7)
        if response_model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(intent="direct", message="直接回答"),
                usage=usage,
            )
        if response_model is GroundedAnswer:
            self.structured_count += 1
            return SimpleNamespace(
                data=GroundedAnswer(
                    answer="报销 EXP-0011 审批记录为已批准 [B1]。",
                    answerable=True,
                    citations=["B1"],
                ),
                usage=usage,
            )
        raise ValueError(f"unsupported response_model: {response_model}")


class FakeExecutionSmokeRAG:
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


def fake_business_tool(deps: Any, tool_name: ToolName, args: dict[str, Any]) -> Any:
    _ = deps
    if tool_name != ToolName.GET_APPROVAL_STATUS:
        raise ValueError(f"unexpected tool: {tool_name}")
    expense_id = str(args.get("expense_id") or "EXP-0011")
    return {
        "approval_id": "APR-0011",
        "expense_id": expense_id,
        "approver_id": "E0011",
        "approver_role": "manager",
        "status": "approved",
        "decision_date": "2026-06-03",
        "comment": "材料齐全，同意报销。",
        "employee_id": "E0002",
        "amount_cny": "220.91",
        "approved_amount_cny": "220.91",
        "expense_status": "approved",
    }


def build_app() -> Any:
    settings = get_settings()
    fail_node = os.getenv("EA_SMOKE_FAIL_NODE", "").strip()
    failed_once = {"done": False}

    def node_hook(node_name: str, state: Any) -> None:
        _ = state
        if (
            fail_node
            and node_name == fail_node
            and not failed_once["done"]
        ):
            failed_once["done"] = True
            raise RuntimeError(f"simulated recoverable failure at {node_name}")

    agentic_module._execute_business_tool = fake_business_tool
    resources = ApiResources(
        settings=settings,
        http_client=httpx.Client(),
        llm_client=FakeExecutionSmokeLLM(),  # type: ignore[arg-type]
        lazy_rag=FakeExecutionSmokeRAG(settings),  # type: ignore[arg-type]
        rag_init_lock=threading.Lock(),
        checkpointer=open_agent_checkpointer(settings),
        session_repository=open_session_repository(settings),
        execution_repository=open_execution_repository(settings),
        execution_node_hook=node_hook if fail_node else None,
    )
    return create_app(settings=settings, resources=resources)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P4.3 Execution Recovery Smoke API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--log-level", default="warning")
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
