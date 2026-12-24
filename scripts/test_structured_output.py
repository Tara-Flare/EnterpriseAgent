"""统一 LLM 客户端结构化输出冒烟测试。"""

from __future__ import annotations

import sys

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.llm import LLMClient, LLMError
from enterpriseagent.schemas.llm import ChatMessage, ChatRole


class AssistantProfile(BaseModel):
    """冒烟测试使用的结构化输出模型。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    role: str = Field(min_length=1)
    capabilities: list[str] = Field(min_length=1)


def main() -> int:
    client = LLMClient()
    try:
        response = client.structured_chat(
            [
                ChatMessage(
                    role=ChatRole.SYSTEM,
                    content="你是星辰科技的企业知识库助手，请严格按 JSON Schema 输出。",
                ),
                ChatMessage(
                    role=ChatRole.USER,
                    content=(
                        "请以 JSON 返回你的名称、角色和三项能力。"
                        "字段为 name、role、capabilities。"
                    ),
                ),
            ],
            AssistantProfile,
        )
    except LLMError as exc:
        print(f"结构化输出冒烟测试失败：{exc}", file=sys.stderr)
        print(
            "提示：当前服务商可能不支持 json_schema 结构化输出，"
            "请记录该限制或更换支持的服务商。",
            file=sys.stderr,
        )
        return 1

    print(response.data.model_dump_json(indent=2))
    print(
        f"model={response.model} "
        f"total_tokens={response.usage.total_tokens} "
        f"latency_ms={response.latency_ms:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
