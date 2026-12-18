"""基于 OpenAI SDK 的统一 LLM 客户端。"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import TypeVar

import openai
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from enterpriseagent.config import Settings, get_settings
from enterpriseagent.llm.exceptions import (
    LLMAPIError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMTruncatedResponseError,
)
from enterpriseagent.schemas.llm import (
    ChatMessage,
    ChatRole,
    LLMResponse,
    StructuredLLMResponse,
    TokenUsage,
    ToolCall,
    ToolCallResponse,
)

logger = logging.getLogger(__name__)

StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class LLMClient:
    """统一封装文本生成、结构化输出与异常处理。"""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or self._build_client()

    @property
    def settings(self) -> Settings:
        """当前生效的配置。"""

        return self._settings

    def _build_client(self) -> OpenAI:
        return OpenAI(
            api_key=self._settings.llm_api_key.get_secret_value(),
            base_url=self._settings.llm_base_url,
            timeout=self._settings.llm_timeout,
            max_retries=self._settings.llm_max_retries,
        )

    def chat(
        self,
        messages: Sequence[ChatMessage | Mapping[str, object]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool | None = None,
    ) -> LLMResponse:
        """执行普通文本生成。"""

        params = self._build_params(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        requested_model = str(params["model"])

        started = perf_counter()
        response = self._request(params)
        latency_ms = (perf_counter() - started) * 1000
        result = self._to_response(response, requested_model, latency_ms)
        self._log_response(result)
        return result

    def structured_chat(
        self,
        messages: Sequence[ChatMessage | Mapping[str, object]],
        response_model: type[StructuredModel],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredLLMResponse[StructuredModel]:
        """使用 JSON Schema 获取结构化输出，并通过 Pydantic 严格校验。"""

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": response_model.model_json_schema(),
                "strict": True,
            },
        }
        params = self._build_params(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
            response_format=response_format,
        )
        requested_model = str(params["model"])

        started = perf_counter()
        response = self._request(params)
        base = self._to_response(response, requested_model, latency_ms=0.0)
        try:
            parsed = response_model.model_validate_json(base.content, strict=True)
        except ValidationError as exc:
            raise LLMStructuredOutputError("结构化输出未通过 Pydantic 校验") from exc

        latency_ms = (perf_counter() - started) * 1000
        result = StructuredLLMResponse[response_model](
            content=base.content,
            model=base.model,
            usage=base.usage,
            latency_ms=latency_ms,
            finish_reason=base.finish_reason,
            data=parsed,
        )
        self._log_response(result)
        return result

    def chat_with_tools(
        self,
        messages: Sequence[ChatMessage | Mapping[str, object]],
        tools: Sequence[Mapping[str, object]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> ToolCallResponse:
        """执行原生 Function Calling，返回文本与结构化工具调用。"""

        if not tools:
            raise LLMConfigurationError("tools 不能为空")
        params = self._build_params(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )
        params["tools"] = list(tools)
        params["tool_choice"] = tool_choice
        requested_model = str(params["model"])

        started = perf_counter()
        response = self._request(params)
        latency_ms = (perf_counter() - started) * 1000
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMResponseError("LLM 响应缺少 choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        content_text = content if isinstance(content, str) else ""

        finish_reason = getattr(choice, "finish_reason", None)
        if not isinstance(finish_reason, str):
            finish_reason = None
        if finish_reason in {"length", "max_tokens"}:
            raise LLMTruncatedResponseError("LLM 响应因达到最大 Token 限制被截断")

        raw_calls = getattr(message, "tool_calls", None) or []
        tool_calls: list[ToolCall] = []
        for raw in raw_calls:
            call_id = getattr(raw, "id", None)
            function = getattr(raw, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            if not isinstance(call_id, str) or not call_id:
                raise LLMResponseError("工具调用缺少 id")
            if not isinstance(name, str) or not name:
                raise LLMResponseError("工具调用缺少名称")
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except json.JSONDecodeError as error:
                    raise LLMResponseError("工具调用参数不是合法 JSON") from error
            elif isinstance(arguments, dict):
                parsed = arguments
            else:
                raise LLMResponseError("工具调用参数缺失或格式非法")
            if not isinstance(parsed, dict):
                raise LLMResponseError("工具调用参数必须是对象")
            tool_calls.append(ToolCall(id=call_id, name=name, arguments=parsed))

        model_name = getattr(response, "model", None)
        if not isinstance(model_name, str) or not model_name:
            model_name = requested_model
        usage = self._to_usage(getattr(response, "usage", None))
        result = ToolCallResponse(
            content=content_text,
            tool_calls=tool_calls,
            model=model_name,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )
        logger.info(
            "LLM 工具调用完成 model=%s tool_calls=%d usage_available=%s "
            "total_tokens=%d latency_ms=%.2f",
            model_name,
            len(tool_calls),
            usage.usage_available,
            usage.total_tokens,
            latency_ms,
        )
        return result

    @staticmethod
    def _validate_tool_sequence(messages: Sequence[ChatMessage]) -> None:
        """校验 Assistant tool_calls 与 Tool 结果消息的完整顺序。"""

        pending: list[str] = []
        seen_ids: set[str] = set()
        for message in messages:
            if message.role == ChatRole.ASSISTANT:
                if pending:
                    raise LLMConfigurationError("Assistant tool_calls 后缺少完整的 Tool 结果")
                if message.tool_calls:
                    ids = [call.id for call in message.tool_calls]
                    if len(ids) != len(set(ids)):
                        raise LLMConfigurationError("同一 Assistant 消息包含重复 tool_call id")
                    duplicate = set(ids) & seen_ids
                    if duplicate:
                        raise LLMConfigurationError("tool_call id 不能重复使用")
                    seen_ids.update(ids)
                    pending.extend(ids)
            elif message.role == ChatRole.TOOL:
                if message.tool_call_id not in pending:
                    raise LLMConfigurationError("Tool 结果 tool_call_id 不存在或顺序非法")
                pending.remove(message.tool_call_id)
            elif pending:
                raise LLMConfigurationError("Assistant tool_calls 后缺少完整的 Tool 结果")
        if pending:
            raise LLMConfigurationError("存在没有 Tool 结果的 tool_call")

    @staticmethod
    def _serialize_message(message: ChatMessage) -> dict[str, object]:
        data = message.model_dump(mode="json", exclude_none=True)
        if message.tool_calls:
            if message.role == ChatRole.ASSISTANT and not message.content.strip():
                data.pop("content", None)
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            call.arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        return data

    def _build_params(
        self,
        messages: Sequence[ChatMessage | Mapping[str, object]],
        *,
        model: str | None,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool | None,
        response_format: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if not messages:
            raise LLMConfigurationError("消息列表不能为空")

        validated = [ChatMessage.model_validate(message) for message in messages]
        self._validate_tool_sequence(validated)
        normalized = [self._serialize_message(message) for message in validated]

        chosen_model = (model or self._settings.llm_model).strip()
        if not chosen_model:
            raise LLMConfigurationError("模型名称不能为空")

        chosen_temperature = (
            self._settings.llm_temperature if temperature is None else temperature
        )
        if not 0.0 <= chosen_temperature <= 2.0:
            raise LLMConfigurationError("temperature 必须在 0.0 到 2.0 之间")

        chosen_max_tokens = (
            self._settings.llm_max_tokens if max_tokens is None else max_tokens
        )
        if chosen_max_tokens is not None and chosen_max_tokens <= 0:
            raise LLMConfigurationError("max_tokens 必须大于 0")

        params: dict[str, object] = {
            "model": chosen_model,
            "messages": normalized,
            "temperature": chosen_temperature,
        }
        if chosen_max_tokens is not None:
            params["max_tokens"] = chosen_max_tokens

        if response_format is not None:
            params["response_format"] = response_format
        elif self._settings.llm_json_mode if json_mode is None else json_mode:
            params["response_format"] = {"type": "json_object"}

        logger.debug(
            "LLM 请求 model=%s message_count=%d json_mode=%s",
            chosen_model,
            len(normalized),
            "response_format" in params,
        )
        return params

    def _request(self, params: dict[str, object]) -> object:
        try:
            response = self._client.chat.completions.create(**params)
        except openai.AuthenticationError as exc:
            raise LLMConfigurationError("LLM 认证失败，请检查 API Key 配置") from exc
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError("LLM 请求超时，请检查网络或超时配置") from exc
        except openai.APIConnectionError as exc:
            raise LLMConnectionError("无法连接 LLM 服务，请检查网络或 Base URL") from exc
        except openai.RateLimitError as exc:
            raise LLMAPIError(
                "LLM 请求触发限流，请稍后重试",
                status_code=getattr(exc, "status_code", 429),
            ) from exc
        except openai.APIStatusError as exc:
            raise LLMAPIError(
                f"LLM API 返回错误状态：{exc.status_code}",
                status_code=exc.status_code,
            ) from exc
        except openai.OpenAIError as exc:
            raise LLMError("LLM 调用失败") from exc
        return response

    def _to_response(
        self,
        response: object,
        requested_model: str,
        latency_ms: float,
    ) -> LLMResponse:
        choices = getattr(response, "choices", None)
        if not choices:
            raise LLMResponseError("LLM 响应缺少 choices")

        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("LLM 响应缺少有效文本内容")

        model = getattr(response, "model", None)
        if not isinstance(model, str) or not model:
            model = requested_model

        finish_reason = getattr(choice, "finish_reason", None)
        if not isinstance(finish_reason, str):
            finish_reason = None
        if finish_reason in {"length", "max_tokens"}:
            raise LLMTruncatedResponseError("LLM 响应因达到最大 Token 限制被截断")

        usage = self._to_usage(getattr(response, "usage", None))
        return LLMResponse(
            content=content,
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _log_response(response: LLMResponse) -> None:
        usage = response.usage
        logger.info(
            "LLM 调用完成 model=%s finish_reason=%s usage_available=%s "
            "prompt_tokens=%d completion_tokens=%d total_tokens=%d latency_ms=%.2f",
            response.model,
            response.finish_reason,
            usage.usage_available,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            response.latency_ms,
        )

    @staticmethod
    def _to_usage(usage: object | None) -> TokenUsage:
        if usage is None:
            return TokenUsage(usage_available=False)

        raw_prompt = getattr(usage, "prompt_tokens", None)
        raw_completion = getattr(usage, "completion_tokens", None)
        raw_total = getattr(usage, "total_tokens", None)
        if raw_prompt is None and raw_completion is None and raw_total is None:
            return TokenUsage(usage_available=False)

        prompt_tokens = int(raw_prompt or 0)
        completion_tokens = int(raw_completion or 0)
        total_tokens = int(raw_total) if raw_total is not None else (
            prompt_tokens + completion_tokens
        )
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
