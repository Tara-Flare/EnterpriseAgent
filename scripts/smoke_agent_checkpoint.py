"""P4.1 PostgreSQL Checkpointer 跨进程 Smoke（Fake LLM，不调用真实模型）。

用法：
  python scripts/smoke_agent_checkpoint.py write --thread-id p41-smoke-a
  python scripts/smoke_agent_checkpoint.py read --thread-id p41-smoke-a
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from types import SimpleNamespace
from typing import Any

from enterpriseagent.agent import (
    AgentDependencies,
    build_agentic_graph,
    run_agentic,
)
from enterpriseagent.agent.checkpoint import open_agent_checkpointer
from enterpriseagent.config import get_settings
from enterpriseagent.rag.schemas import GroundedAnswer, RetrievalResult
from enterpriseagent.schemas.agent import FallbackDecision, ToolName
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.llm import TokenUsage, ToolCall, ToolCallResponse
from enterpriseagent.tools.business import UserContext


def make_chunk() -> Chunk:
    content = "P5 员工北京住宿标准为 550 元/晚。"
    return Chunk(
        chunk_id="chk_0000000000000901",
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


class FakeSmokeLLM:
    def __init__(self, question: str) -> None:
        self.calls = [
            [
                ToolCall(
                    id="c1",
                    name=ToolName.SEARCH_KNOWLEDGE.value,
                    arguments={"query": "北京住宿标准"},
                ),
                ToolCall(
                    id="c2",
                    name=ToolName.GET_EMPLOYEE_PROFILE.value,
                    arguments={},
                ),
            ],
            [],
        ]
        self.answer = GroundedAnswer(
            answer=f"Fake LLM 完成：{question} [C1][B1]",
            answerable=True,
            citations=["C1", "B1"],
        )

    def chat_with_tools(self, messages, tools, **kwargs) -> ToolCallResponse:
        calls = self.calls.pop(0) if self.calls else []
        return ToolCallResponse(
            content="",
            tool_calls=calls,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            latency_ms=1.0,
            finish_reason="tool_calls" if calls else "stop",
        )

    def structured_chat(self, messages, response_model, **kwargs):
        if response_model is FallbackDecision:
            return SimpleNamespace(
                data=FallbackDecision(intent="direct", message="直接回答"),
                usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )
        return SimpleNamespace(
            data=self.answer,
            usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )


class FakeSmokeRAG:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.chunks = [make_chunk()]

    def retrieve(self, query, role, **kwargs) -> RetrievalResult:
        return RetrievalResult(
            status="success",
            query=query,
            role=Role(role),
            strategy=ChunkStrategy.MARKDOWN_STRUCTURE,
            chunks=self.chunks,
            scores={chunk.chunk_id: 0.9 for chunk in self.chunks},
            token_usage={"query_embedding": 4},
            token_usage_available={"query_embedding": True},
            retrieval_details={"rerank_status": "not_used"},
            latencies_ms={"retrieval_ms": 1.0},
        )


def make_deps(settings: Any, question: str) -> AgentDependencies:
    return AgentDependencies(
        llm_client=FakeSmokeLLM(question),  # type: ignore[arg-type]
        rag_pipeline=FakeSmokeRAG(settings),  # type: ignore[arg-type]
        db_client=object(),  # type: ignore[arg-type]
        user_context=UserContext(
            employee_id="E0002",
            role=Role.EMPLOYEE,
            department=DepartmentId.HR,
        ),
        top_k=5,
        current_date=date(2026, 12, 16),
    )


def fake_business_tool(deps: Any, tool_name: ToolName, args: dict[str, Any]) -> Any:
    _ = deps, args
    if tool_name != ToolName.GET_EMPLOYEE_PROFILE:
        raise ValueError(f"unexpected tool: {tool_name}")
    return {
        "employee_id": "E0002",
        "full_name": "测试员工",
        "job_level": "P1",
        "department": "hr",
        "role": "employee",
    }


def _state_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def write_checkpoint(settings: Any, thread_id: str, question: str) -> int:
    import enterpriseagent.agent.agentic as agentic_module

    resource = open_agent_checkpointer(settings)
    try:
        if resource.backend != "postgres" or resource.saver is None:
            print(
                "请设置 AGENT_CHECKPOINT_BACKEND=postgres 和 POSTGRES_DSN",
                file=sys.stderr,
            )
            return 2
        original = agentic_module._execute_business_tool
        agentic_module._execute_business_tool = fake_business_tool
        try:
            result = run_agentic(
                question,
                make_deps(settings, question),
                checkpointer=resource.saver,
                thread_id=thread_id,
            )
        finally:
            agentic_module._execute_business_tool = original
        print("write_ok")
        print("backend=postgres")
        print(f"thread_id={thread_id}")
        print(f"status={result.status.value}")
        print(f"answer={result.answer}")
        print(f"execution_trace_entries={len(result.execution_trace)}")
        print(f"knowledge_chunks={len(result.knowledge_chunks)}")
        print(f"business_evidence={len(result.business_evidence)}")
        print(f"citations={[item.label for item in result.citations]}")
        print(f"business_sources={[item.label for item in result.business_sources]}")
        print(f"iterations={result.iterations}")
        print(f"tool_calls={result.executed_tool_call_count}")
        print(f"token_usage={result.token_usage}")
        return 0
    finally:
        resource.close()


def read_checkpoint(
    settings: Any,
    thread_id: str,
    other_thread_id: str,
) -> int:
    resource = open_agent_checkpointer(settings)
    try:
        if resource.backend != "postgres" or resource.saver is None:
            print(
                "请设置 AGENT_CHECKPOINT_BACKEND=postgres 和 POSTGRES_DSN",
                file=sys.stderr,
            )
            return 2
        compiled = build_agentic_graph(checkpointer=resource.saver)
        snapshot = compiled.get_state(_state_config(thread_id))
        values = dict(snapshot.values or {})
        if not values:
            print(f"state_not_found thread_id={thread_id}", file=sys.stderr)
            return 1
        other = compiled.get_state(_state_config(other_thread_id))
        other_values = dict(other.values or {})
        runtime_keys = {"deps", "llm_client", "rag_pipeline", "db_client"}
        persisted_runtime_keys = sorted(runtime_keys & set(values))
        if persisted_runtime_keys:
            print(
                f"runtime_keys_persisted={persisted_runtime_keys}",
                file=sys.stderr,
            )
            return 1
        messages = values.get("messages", [])
        assistant_calls = [
            call
            for message in messages
            for call in (message.tool_calls or [])
        ]
        print("read_ok")
        print("backend=postgres")
        print(f"thread_id={thread_id}")
        print(f"status={values.get('status')}")
        print(f"answer={values.get('answer')}")
        print(f"messages_type={type(messages[0]).__name__ if messages else None}")
        print(
            "tool_call_type="
            f"{type(assistant_calls[0]).__name__ if assistant_calls else None}"
        )
        knowledge = values.get("knowledge_evidence", [])
        citations = values.get("citations", [])
        business_sources = values.get("business_sources", [])
        print(
            "knowledge_type="
            f"{type(knowledge[0]).__name__ if knowledge else None}"
        )
        print(
            "citation_type="
            f"{type(citations[0]).__name__ if citations else None}"
        )
        print(
            "business_source_type="
            f"{type(business_sources[0]).__name__ if business_sources else None}"
        )
        print(f"iteration_count={values.get('iteration_count')}")
        print(f"executed_tool_call_count={values.get('executed_tool_call_count')}")
        print(f"token_usage={values.get('token_usage')}")
        other_runtime_keys = sorted(runtime_keys & set(other_values))
        isolation_ok = (
            not other_runtime_keys
            and (
                not other_values
                or other_values.get("answer") != values.get("answer")
            )
        )
        print(f"persisted_runtime_keys={persisted_runtime_keys}")
        print(f"other_thread_has_state={bool(other_values)}")
        print(f"other_thread_answer={other_values.get('answer')}")
        print(f"other_thread_runtime_keys={other_runtime_keys}")
        print(f"isolation_ok={isolation_ok}")
        return 0 if isolation_ok else 1
    finally:
        resource.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P4.1 PostgreSQL Checkpointer Smoke")
    parser.add_argument("mode", choices=["write", "read"])
    parser.add_argument("--thread-id", default="p41-smoke-a")
    parser.add_argument("--other-thread-id", default="p41-smoke-other")
    parser.add_argument(
        "--question",
        default="我的北京住宿标准是多少？",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    if args.mode == "write":
        return write_checkpoint(settings, args.thread_id, args.question)
    return read_checkpoint(settings, args.thread_id, args.other_thread_id)


if __name__ == "__main__":
    raise SystemExit(main())
