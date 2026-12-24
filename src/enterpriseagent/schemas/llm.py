"""LLM 调用的数据模型。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChatRole(StrEnum):
    """对话消息角色。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(BaseModel):
    """一次原生工具调用。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """单条对话消息，支持 Assistant tool_calls 与 Tool 结果。"""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def validate_message(self) -> ChatMessage:
        has_content = bool(self.content.strip())
        if self.role == ChatRole.TOOL:
            if not has_content:
                raise ValueError("Tool 消息内容不能为空")
            if not self.tool_call_id:
                raise ValueError("Tool 消息必须包含 tool_call_id")
            if self.tool_calls:
                raise ValueError("Tool 消息不能包含 tool_calls")
        elif self.role == ChatRole.ASSISTANT:
            if self.tool_call_id:
                raise ValueError("Assistant 消息不能包含 tool_call_id")
            if not has_content and not self.tool_calls:
                raise ValueError("Assistant 消息必须包含 content 或 tool_calls")
        else:
            if not has_content:
                raise ValueError("消息内容不能为空或仅包含空白字符")
            if self.tool_calls or self.tool_call_id:
                raise ValueError("System/User 消息不能包含工具字段")
        return self


class TokenUsage(BaseModel):
    """Token 用量统计。"""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    usage_available: bool = True


class LLMResponse(BaseModel):
    """普通文本生成结果。"""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)
    finish_reason: str | None = None


StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class StructuredLLMResponse(LLMResponse, Generic[StructuredModel]):
    """结构化生成结果，包含原始文本与校验后的模型对象。"""

    data: StructuredModel


class ToolCallResponse(BaseModel):
    """原生 Function Calling 响应。"""

    model_config = ConfigDict(extra="forbid")

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(ge=0.0)
    finish_reason: str | None = None
