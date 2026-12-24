"""轻量 Token 估算与模型输入预算计算。

当前环境没有与线上模型精确匹配的本地 Tokenizer，因此采用确定性字符启发式
估算。估算结果用于应用层输入预算防护，不等同于模型供应商实际 Token 计数。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

TOKEN_ESTIMATE_METHOD = "heuristic_cjk_ascii_v1"
TOKEN_ESTIMATE_APPROXIMATE = True
TOKEN_ESTIMATE_LIMITATION = (
    "当前环境没有与当前模型精确匹配的本地 Tokenizer；"
    "使用非 ASCII 字符逐字符计 1 token、ASCII 字符约 4 字符/token 的保守启发式估算，"
    "不等同于模型供应商实际 Token 计数。"
)
MESSAGE_OVERHEAD_TOKENS = 4
TOOL_CALL_OVERHEAD_TOKENS = 4
TOOL_SCHEMA_OVERHEAD_TOKENS = 8
RESPONSE_FORMAT_OVERHEAD_TOKENS = 8

DEFAULT_CONTEXT_WINDOW = 131072
DEFAULT_OUTPUT_RESERVE_TOKENS = 4096
DEFAULT_INPUT_SAFETY_MARGIN_TOKENS = 1024
DEFAULT_HISTORY_TOKEN_BUDGET = 4096


@dataclass(frozen=True)
class InputBudget:
    """模型请求可用输入预算的分解结果。"""

    context_window: int
    output_reserve: int
    safety_margin: int
    application_limit: int | None
    input_budget: int


def _compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def estimate_text_tokens(text: str) -> int:
    """保守估算文本输入 Token；空文本返回 0。"""

    if not text:
        return 0
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    non_ascii_chars = len(text) - ascii_chars
    ascii_tokens = math.ceil(ascii_chars / 4) if ascii_chars else 0
    return max(1, non_ascii_chars + ascii_tokens)


def _message_fields(message: Any) -> tuple[str, str, Any, str | None]:
    if isinstance(message, Mapping):
        role = message.get("role", "")
        content = message.get("content", "")
        tool_calls = message.get("tool_calls") or []
        tool_call_id = message.get("tool_call_id")
    else:
        role_obj = getattr(message, "role", "")
        role = getattr(role_obj, "value", role_obj)
        content = getattr(message, "content", "")
        raw_calls = getattr(message, "tool_calls", None) or []
        tool_calls = [
            call.model_dump(mode="json", exclude_none=True)
            if hasattr(call, "model_dump")
            else call
            for call in raw_calls
        ]
        tool_call_id = getattr(message, "tool_call_id", None)
    return (
        str(role or ""),
        str(content or ""),
        tool_calls,
        str(tool_call_id) if tool_call_id else None,
    )


def estimate_message_tokens(message: Any) -> int:
    """估算单条消息 Token，包含角色/消息包装与工具调用参数。"""

    role, content, tool_calls, tool_call_id = _message_fields(message)
    total = MESSAGE_OVERHEAD_TOKENS
    total += estimate_text_tokens(role)
    total += estimate_text_tokens(content)
    if tool_calls:
        total += estimate_text_tokens(_compact_json(list(tool_calls)))
        total += TOOL_CALL_OVERHEAD_TOKENS * len(list(tool_calls))
    if tool_call_id:
        total += estimate_text_tokens(tool_call_id)
    return total


def estimate_messages_tokens(messages: Sequence[Any]) -> int:
    """估算 messages 列表输入 Token。"""

    return sum(estimate_message_tokens(message) for message in messages)


def estimate_tool_schemas_tokens(
    tools: Sequence[Mapping[str, object]] | None,
) -> int:
    """估算 Function Calling tool schemas 输入 Token。"""

    if not tools:
        return 0
    tool_list = list(tools)
    return (
        estimate_text_tokens(_compact_json(tool_list))
        + TOOL_SCHEMA_OVERHEAD_TOKENS * len(tool_list)
    )


def estimate_response_format_tokens(
    response_format: Mapping[str, object] | None,
) -> int:
    """估算结构化输出 response_format/JSON Schema 输入 Token。"""

    if not response_format:
        return 0
    return (
        estimate_text_tokens(_compact_json(dict(response_format)))
        + RESPONSE_FORMAT_OVERHEAD_TOKENS
    )


def estimate_request_input_tokens(
    messages: Sequence[Any],
    *,
    tools: Sequence[Mapping[str, object]] | None = None,
    response_format: Mapping[str, object] | None = None,
) -> int:
    """估算一次模型请求的全部输入 Token（messages + tools + response_format）。"""

    return (
        estimate_messages_tokens(messages)
        + estimate_tool_schemas_tokens(tools)
        + estimate_response_format_tokens(response_format)
    )


def compute_input_budget(
    *,
    context_window: int,
    output_reserve: int,
    safety_margin: int,
    application_limit: int | None = None,
) -> InputBudget:
    """计算输入预算：min(应用层上限, 上下文窗口 - 输出预留 - 安全余量)。"""

    if (
        isinstance(context_window, bool)
        or not isinstance(context_window, int)
        or context_window <= 0
    ):
        raise ValueError("模型上下文窗口必须为正整数")
    if (
        isinstance(output_reserve, bool)
        or not isinstance(output_reserve, int)
        or output_reserve < 0
    ):
        raise ValueError("输出预留 Token 不能为负数")
    if (
        isinstance(safety_margin, bool)
        or not isinstance(safety_margin, int)
        or safety_margin < 0
    ):
        raise ValueError("输入安全余量 Token 不能为负数")
    if application_limit is not None and (
        isinstance(application_limit, bool)
        or not isinstance(application_limit, int)
        or application_limit <= 0
    ):
        raise ValueError("应用层输入预算必须为正整数")
    available = context_window - output_reserve - safety_margin
    if available <= 0:
        raise ValueError("模型上下文窗口扣除输出预留与安全余量后无可用输入预算")
    if application_limit is not None:
        available = min(available, application_limit)
    return InputBudget(
        context_window=context_window,
        output_reserve=output_reserve,
        safety_margin=safety_margin,
        application_limit=application_limit,
        input_budget=available,
    )


def budget_from_settings(
    settings: Any,
    *,
    requested_max_tokens: int | None = None,
) -> InputBudget:
    """从 Settings 构造输入预算；实际输出预留取配置值与请求 max_tokens 较大者。"""

    context_window = getattr(settings, "llm_context_window", DEFAULT_CONTEXT_WINDOW)
    output_reserve = getattr(
        settings,
        "llm_output_reserve_tokens",
        DEFAULT_OUTPUT_RESERVE_TOKENS,
    )
    if requested_max_tokens is not None:
        output_reserve = max(int(output_reserve), int(requested_max_tokens))
    safety_margin = getattr(
        settings,
        "llm_input_safety_margin_tokens",
        DEFAULT_INPUT_SAFETY_MARGIN_TOKENS,
    )
    application_limit = getattr(settings, "llm_input_budget_tokens", None)
    return compute_input_budget(
        context_window=int(context_window),
        output_reserve=int(output_reserve),
        safety_margin=int(safety_margin),
        application_limit=(
            int(application_limit) if application_limit is not None else None
        ),
    )
