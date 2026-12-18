"""LLM 客户端统一异常。"""

from __future__ import annotations


class LLMError(Exception):
    """LLM 相关异常基类。"""


class LLMConfigurationError(LLMError):
    """配置或调用参数不合法。"""


class LLMTimeoutError(LLMError):
    """请求超时。"""


class LLMConnectionError(LLMError):
    """网络连接失败。"""


class LLMAPIError(LLMError):
    """服务端返回错误状态。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMResponseError(LLMError):
    """响应内容缺失或格式不符合预期。"""


class LLMTruncatedResponseError(LLMResponseError):
    """响应因达到最大 Token 限制被截断。"""


class LLMStructuredOutputError(LLMResponseError):
    """结构化输出无法通过 Pydantic 校验。"""
