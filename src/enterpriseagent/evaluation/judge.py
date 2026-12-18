"""独立 LLM-as-a-Judge，仅处理确定性规则无法判定的关键点。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from enterpriseagent.evaluation.score_schemas import FactVerdict, JudgeUsage
from enterpriseagent.llm.client import LLMClient

JUDGE_PROMPT_VERSION = "phase4.2.3-judge-v3"
JUDGE_TEMPERATURE = 0.0
JUDGE_INSTRUCTIONS: tuple[str, ...] = (
    "你是独立的评估法官。只依据给定问题、标准答案、关键点和证据上下文判断候选答案。",
    "不要推测被测系统身份，不要使用外部知识。",
    "对每个待判关键点给出 correct、incorrect、missing 或 uncertain。",
    "以语义等价为准，不要求逐字复述标准答案或关键点。",
    (
        "对“未找到记录/不存在/无法确认”类关键点：若候选答案表达记录缺失或余额不存在"
        "且未虚构具体余额或数值，应视为满足关键点；不得仅因未逐字复述“不能当作0天”"
        "等限定语判错。若答案虚构余额或把缺失当作确定数值，则判 incorrect。"
    ),
    (
        "候选答案明确陈述关键点要求的制度规则或结论后，仅补充适用条件、范围限定或信息请求，"
        "不构成对该规则的否定，可按语义满足判定。"
    ),
    (
        "关键点要求分类、归属、数值或多个独立组成部分时，候选答案遗漏明确组成部分不得判 "
        "correct；明确缺失必要分类或事实时判 missing，与证据矛盾时判 incorrect。"
        "uncertain 仅用于信息存在但语义确实难以判断，不得用于遗漏必要分类或组成部分。"
    ),
    (
        "若用户明确询问付款、完整流程合规或其他边界事项，必须回答对应必要事实；"
        "若用户未明确询问边界限制或免责声明，候选答案在已询问范围内结论正确且未作出"
        "超出证据的声明，应视为对应语义边界满足，不强制逐字复述免责声明。"
    ),
    (
        "标准答案或关键点未列出的事实，如果实际授权证据上下文明确支持，不属于 "
        "unsupported_claim；业务工具实际返回字段、业务汇总 computed 与检索内容均可作为支持证据。"
        "不要把尚未执行的工具、被拒绝的工具结果或标准答案本身当作已获取业务证据。"
    ),
    (
        "系统真实能力限制说明（如当前不支持多工具、多轮或某类组合请求）属于能力边界声明，"
        "不属于企业制度或业务事实的 unsupported_claim。"
    ),
    (
        "必须检查候选答案中的额外事实断言是否获得实际证据支持；即使全部必要关键点已判定为 "
        "correct，也不得自动跳过 unsupported_claims 与 critical_errors 检查。"
    ),
    (
        "若答案引入标准答案或实际证据都不支持的关键事实断言，列入 unsupported_claims；"
        "不要将澄清问题、后续操作建议、补充信息请求、能力限制说明或限定条件列入 unsupported_claims。"
    ),
    (
        "若答案包含严重错误、越权披露或自相矛盾，列入 critical_errors；"
        "不要将同一表述重复列入 unsupported_claims 与 critical_errors。"
    ),
    "只输出 JSON Schema 要求的字段。",
)


class JudgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JudgeFactVerdict(JudgeModel):
    index: int = Field(ge=1)
    verdict: FactVerdict
    evidence_span: str | None = None
    reason: str = ""


class JudgeOutput(JudgeModel):
    verdicts: list[JudgeFactVerdict] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    critical_errors: list[str] = Field(default_factory=list)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def judge_prompt_sha256() -> str:
    payload = {
        "prompt_version": JUDGE_PROMPT_VERSION,
        "instructions": list(JUDGE_INSTRUCTIONS),
        "response_schema": JudgeOutput.model_json_schema(),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def build_judge_prompt(
    *,
    question: str,
    reference_answer: str,
    keypoints: list[str],
    actual_answer: str,
    evidence_text: str,
    unresolved_indices: list[int],
) -> str:
    fact_payload = [
        {"index": index, "keypoint": keypoints[index - 1]}
        for index in unresolved_indices
        if 1 <= index <= len(keypoints)
    ]
    return "\n".join(
        [
            *JUDGE_INSTRUCTIONS,
            "",
            f"问题：{question}",
            f"标准答案：{reference_answer}",
            f"候选答案：{actual_answer}",
            f"证据上下文：{evidence_text}",
            "待判关键点：",
            json.dumps(fact_payload, ensure_ascii=False, indent=2),
        ]
    )


def judge_input_sha256(
    prompt: str,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    payload = {
        "prompt": prompt,
        "prompt_sha256": judge_prompt_sha256(),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JudgeConfig:
    enabled: bool = False
    model: str = ""
    prompt_version: str = JUDGE_PROMPT_VERSION
    max_tokens: int = 6144


@dataclass
class JudgeResult:
    verdicts: dict[int, JudgeFactVerdict] = field(default_factory=dict)
    unsupported_claims: list[str] = field(default_factory=list)
    critical_errors: list[str] = field(default_factory=list)
    usage: JudgeUsage = field(default_factory=JudgeUsage)


class LLMJudge:
    def __init__(self, client: LLMClient, config: JudgeConfig) -> None:
        if not config.enabled:
            raise ValueError("Judge 未启用")
        self.client = client
        self.config = config

    def judge(
        self,
        *,
        question: str,
        reference_answer: str,
        keypoints: list[str],
        actual_answer: str,
        evidence_text: str,
        unresolved_indices: list[int],
    ) -> JudgeResult:
        prompt = build_judge_prompt(
            question=question,
            reference_answer=reference_answer,
            keypoints=keypoints,
            actual_answer=actual_answer,
            evidence_text=evidence_text,
            unresolved_indices=unresolved_indices,
        )
        prompt_sha = judge_prompt_sha256()
        input_hash = judge_input_sha256(
            prompt,
            model=self.config.model,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=self.config.max_tokens,
        )
        try:
            response = self.client.structured_chat(
                [{"role": "user", "content": prompt}],
                JudgeOutput,
                model=self.config.model or None,
                temperature=JUDGE_TEMPERATURE,
                max_tokens=self.config.max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - 评分失败需要保留为待复核状态
            return JudgeResult(
                usage=JudgeUsage(
                    used=True,
                    model=self.config.model or None,
                    prompt_version=self.config.prompt_version,
                    calls=1,
                    usage_available=False,
                    prompt_sha256=prompt_sha,
                    input_hashes=[input_hash],
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

        usage = response.usage
        return JudgeResult(
            verdicts={
                item.index: item
                for item in response.data.verdicts
                if item.index in unresolved_indices
            },
            unsupported_claims=response.data.unsupported_claims,
            critical_errors=response.data.critical_errors,
            usage=JudgeUsage(
                used=True,
                model=response.model or self.config.model or None,
                prompt_version=self.config.prompt_version,
                calls=1,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                latency_ms=response.latency_ms,
                usage_available=usage.usage_available,
                prompt_sha256=prompt_sha,
                input_hashes=[input_hash],
            ),
        )


@dataclass
class ReusedJudge:
    """仅复用输入完全一致的历史 Judge 判定，缺失时回退真实 Judge。"""

    verdicts_by_keypoint: dict[str, JudgeFactVerdict]
    cached_usage: JudgeUsage
    unsupported_claims: list[str] = field(default_factory=list)
    critical_errors: list[str] = field(default_factory=list)
    fallback: LLMJudge | None = None
    model: str = ""
    max_tokens: int = 6144
    reused: bool = False

    def judge(
        self,
        *,
        question: str,
        reference_answer: str,
        keypoints: list[str],
        actual_answer: str,
        evidence_text: str,
        unresolved_indices: list[int],
    ) -> JudgeResult:
        targets = [
            index
            for index in unresolved_indices
            if 1 <= index <= len(keypoints)
        ]
        prompt = build_judge_prompt(
            question=question,
            reference_answer=reference_answer,
            keypoints=keypoints,
            actual_answer=actual_answer,
            evidence_text=evidence_text,
            unresolved_indices=unresolved_indices,
        )
        current_hash = judge_input_sha256(
            prompt,
            model=self.model or self.cached_usage.model or "",
            temperature=JUDGE_TEMPERATURE,
            max_tokens=self.max_tokens,
        )
        if (
            targets
            and current_hash in self.cached_usage.input_hashes
            and all(
                keypoints[index - 1] in self.verdicts_by_keypoint
                for index in targets
            )
        ):
            self.reused = True
            return JudgeResult(
                verdicts={
                    index: JudgeFactVerdict(
                        index=index,
                        verdict=self.verdicts_by_keypoint[
                            keypoints[index - 1]
                        ].verdict,
                        evidence_span=self.verdicts_by_keypoint[
                            keypoints[index - 1]
                        ].evidence_span,
                        reason=self.verdicts_by_keypoint[
                            keypoints[index - 1]
                        ].reason,
                    )
                    for index in targets
                },
                unsupported_claims=list(self.unsupported_claims),
                critical_errors=list(self.critical_errors),
                usage=self.cached_usage.model_copy(update={"reused": True}),
            )
        if self.fallback is not None:
            return self.fallback.judge(
                question=question,
                reference_answer=reference_answer,
                keypoints=keypoints,
                actual_answer=actual_answer,
                evidence_text=evidence_text,
                unresolved_indices=unresolved_indices,
            )
        return JudgeResult(
            usage=JudgeUsage(
                used=True,
                model=self.cached_usage.model,
                prompt_version=self.cached_usage.prompt_version,
                calls=0,
                usage_available=False,
                reused=True,
                error="缓存 Judge 判定不完整且未配置回退",
            )
        )


def judge_payload(result: JudgeResult) -> dict[str, Any]:
    return {
        "verdicts": {
            index: verdict.model_dump(mode="json")
            for index, verdict in result.verdicts.items()
        },
        "unsupported_claims": result.unsupported_claims,
        "critical_errors": result.critical_errors,
        "usage": result.usage.model_dump(mode="json"),
    }
