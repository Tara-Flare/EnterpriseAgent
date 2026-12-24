"""统一 LLM 客户端普通文本生成冒烟测试。"""

from __future__ import annotations

from enterpriseagent.llm import LLMClient
from enterpriseagent.schemas.llm import ChatMessage, ChatRole


def main() -> int:
    client = LLMClient()
    response = client.chat(
        [
            ChatMessage(role=ChatRole.SYSTEM, content="你是星辰科技的企业知识库助手。"),
            ChatMessage(role=ChatRole.USER, content="请简单介绍一下你自己。"),
        ]
    )

    print(response.content)
    print(
        f"model={response.model} "
        f"prompt_tokens={response.usage.prompt_tokens} "
        f"completion_tokens={response.usage.completion_tokens} "
        f"total_tokens={response.usage.total_tokens} "
        f"latency_ms={response.latency_ms:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
