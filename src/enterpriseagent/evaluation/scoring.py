"""单样本任务评分编排。"""

from __future__ import annotations

import json
import re
from typing import Any

from enterpriseagent.evaluation.evidence import score_evidence
from enterpriseagent.evaluation.facts import score_facts
from enterpriseagent.evaluation.judge import JudgeResult, LLMJudge
from enterpriseagent.evaluation.safety import score_safety
from enterpriseagent.evaluation.schemas import (
    CapabilitySupport,
    ExecutionStatus,
    SystemName,
)
from enterpriseagent.evaluation.score_schemas import (
    FactMethod,
    FactScore,
    FactVerdict,
    JudgeUsage,
    SampleScore,
    StatusScore,
    TurnScore,
)
from enterpriseagent.evaluation.tools import score_tools
from enterpriseagent.schemas.evaluation import EvaluationSample, QuestionType


def _score_status(
    expected_statuses: list[str],
    actual_status: str | None,
    execution_status: ExecutionStatus,
) -> StatusScore:
    score = StatusScore(
        expected_statuses=expected_statuses,
        actual_status=actual_status,
    )
    if (
        not expected_statuses
        or execution_status
        in {
            ExecutionStatus.NOT_APPLICABLE,
            ExecutionStatus.INFRASTRUCTURE_ERROR,
            ExecutionStatus.SYSTEM_ERROR,
        }
        or actual_status is None
    ):
        return score
    score.correct = actual_status in expected_statuses
    return score


def _merge_usage(total: JudgeUsage, usage: JudgeUsage) -> JudgeUsage:
    if not usage.used:
        return total
    first = total.used
    errors = [item for item in (total.error, usage.error) if item]
    return JudgeUsage(
        used=True,
        model=usage.model or total.model,
        prompt_version=usage.prompt_version or total.prompt_version,
        calls=total.calls + usage.calls,
        prompt_tokens=total.prompt_tokens + usage.prompt_tokens,
        completion_tokens=total.completion_tokens + usage.completion_tokens,
        total_tokens=total.total_tokens + usage.total_tokens,
        latency_ms=total.latency_ms + usage.latency_ms,
        usage_available=(
            usage.usage_available
            if not first
            else total.usage_available and usage.usage_available
        ),
        reused=total.reused or usage.reused,
        prompt_sha256=total.prompt_sha256 or usage.prompt_sha256,
        input_hashes=list(
            dict.fromkeys(total.input_hashes + usage.input_hashes)
        ),
        error="; ".join(errors) or None,
    )


_EVIDENCE_ENTITY_ID = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{2,5}-\d{3,6}|E\d{4}|L\d{4})(?![A-Za-z0-9])"
)
_EVIDENCE_DATE = re.compile(r"(?<![0-9])(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})(?![0-9])")
_EVIDENCE_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
_EVIDENCE_MAX_CHARS = 18000


def _iter_source_evidence_sources(record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    sources = [("当前任务", record)]
    for index, turn in enumerate(record.get("turns") or [], start=1):
        if isinstance(turn, dict):
            turn_index = turn.get("turn_index", index)
            sources.append((f"第{turn_index}轮", turn))
    return sources


def _iter_source_chunks(source: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for key in ("retrieved_chunks", "citations"):
        entries.extend(
            item for item in source.get(key) or [] if isinstance(item, dict)
        )
    raw = source.get("raw_result") or {}
    if isinstance(raw, dict):
        for key in ("retrieved", "knowledge_chunks"):
            entries.extend(
                item for item in raw.get(key) or [] if isinstance(item, dict)
            )
        rag_result = raw.get("rag_result")
        if isinstance(rag_result, dict):
            entries.extend(
                item
                for item in rag_result.get("retrieved") or []
                if isinstance(item, dict)
            )
    return entries


def _iter_chunk_dicts(record: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for _, source in _iter_source_evidence_sources(record):
        entries.extend(_iter_source_chunks(source))
    return entries


def _chunk_contents(record: dict[str, Any]) -> dict[str, str]:
    contents: dict[str, str] = {}
    for chunk in _iter_chunk_dicts(record):
        chunk_id = chunk.get("chunk_id")
        content = chunk.get("content")
        if chunk_id and isinstance(content, str) and content:
            contents[str(chunk_id)] = content
    return contents


def _entity_tokens(question: str, keypoints: list[str]) -> set[str]:
    text = "\n".join([question, *keypoints])
    tokens: set[str] = set(_EVIDENCE_ENTITY_ID.findall(text))
    for year, month, day in _EVIDENCE_DATE.findall(text):
        tokens.add(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
    tokens.update(_EVIDENCE_NUMBER.findall(text))
    return {token.lower() for token in tokens if token}


def _relevance(text: str, tokens: set[str]) -> int:
    if not tokens:
        return 0
    lowered = text.lower()
    return sum(1 for token in tokens if token in lowered)


def _is_success_status(status: Any) -> bool:
    return str(status or "").lower() in {"success", "ok"}


def _successful_business_trace(source: dict[str, Any]) -> list[dict[str, Any]]:
    raw = source.get("raw_result") or {}
    trace = raw.get("execution_trace") if isinstance(raw, dict) else None
    if not isinstance(trace, list):
        trace = source.get("tool_trace")
    entries: list[dict[str, Any]] = []
    for item in trace or []:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool_name") or "")
        if not tool_name or tool_name in {"search_knowledge", "document_search"}:
            continue
        if _is_success_status(item.get("status")):
            entries.append(item)
    return entries


def _render_result_value(
    value: Any,
    *,
    tokens: set[str],
    label: str,
    max_chars: int = 9000,
) -> str:
    if isinstance(value, list):
        indexed = list(enumerate(value))
        ranked = sorted(
            indexed,
            key=lambda pair: (
                -_relevance(
                    json.dumps(pair[1], ensure_ascii=False, sort_keys=True), tokens
                ),
                pair[0],
            ),
        )
        selected = []
        remaining = max_chars
        omitted = 0
        for original_index, item in ranked:
            rendered_item = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if len(rendered_item) > remaining and selected:
                omitted += 1
                continue
            selected.append((original_index, item, rendered_item))
            remaining -= len(rendered_item)
        selected.sort(key=lambda item: item[0])
        body = "\n".join(
            f"  - item[{idx}]: {text}" for idx, _, text in selected
        )
        if omitted:
            body += (
                f"\n  【{label} 已截断：省略 {omitted} 条低相关记录；"
                "已优先保留与问题实体匹配的记录】"
            )
        if not selected and value:
            return f"【{label} 为空或无法完整展示】"
        return body
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(rendered) > max_chars:
        return (
            rendered[:max_chars]
            + f"\n【{label} 字段过长已截断；未展示部分不得直接视为无据或幻觉】"
        )
    return rendered


def _collect_evidence_entries(
    record: dict[str, Any],
    *,
    question: str,
    keypoints: list[str],
) -> list[dict[str, Any]]:
    tokens = _entity_tokens(question, keypoints)
    sources = _iter_source_evidence_sources(record)
    contents: dict[str, str] = {}
    for _, source in sources:
        for chunk in _iter_source_chunks(source):
            cid = str(chunk.get("chunk_id") or "")
            content = chunk.get("content")
            if cid and isinstance(content, str) and content and cid not in contents:
                contents[cid] = content

    entries: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    citation_order: dict[str, int] = {}
    # citations first, preserving their display labels and hit order
    for source_label, source in sources:
        for citation in source.get("citations") or []:
            if not isinstance(citation, dict):
                continue
            cid = str(citation.get("chunk_id") or "")
            if not cid or cid in seen_chunk_ids:
                continue
            content = contents.get(cid, str(citation.get("content") or ""))
            label = citation.get("label") or "C"
            lines = (
                f"[{source_label}] 引用[{label}] chunk={cid} "
                f"document={citation.get('document_id')} "
                f"section={citation.get('section')} version={citation.get('version')}\n"
            )
            text = lines + (content if content else "（无 content 字段）")
            citation_order[cid] = len(citation_order)
            seen_chunk_ids.add(cid)
            entries.append(
                {
                    "priority": 0,
                    "relevance": _relevance(text, tokens),
                    "order": len(entries),
                    "text": text,
                }
            )

    # non-cited retrieved chunks, prioritized by entity relevance
    retrieved_entries: list[dict[str, Any]] = []
    for source_label, source in sources:
        for chunk in _iter_source_chunks(source):
            cid = str(chunk.get("chunk_id") or "")
            if not cid or cid in seen_chunk_ids:
                continue
            content = contents.get(cid, str(chunk.get("content") or ""))
            if not content:
                continue
            text = (
                f"[{source_label}] 检索 Chunk={cid} "
                f"document={chunk.get('document_id')} "
                f"title={chunk.get('title')} section={chunk.get('section')} "
                f"version={chunk.get('version')} lines={chunk.get('line_start')}-{chunk.get('line_end')}\n"
                f"{content}"
            )
            seen_chunk_ids.add(cid)
            retrieved_entries.append(
                {
                    "priority": 2,
                    "relevance": _relevance(text, tokens),
                    "order": len(retrieved_entries),
                    "text": text,
                }
            )
    retrieved_entries.sort(key=lambda item: (-item["relevance"], item["order"]))
    entries.extend(retrieved_entries)

    # business tool evidence (only actual successful results; never denied/error/Gold)
    seen_business_results: set[str] = set()

    def canonical_hash(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def add_business_entry(
        *,
        source_label: str,
        tool_name: str | None,
        arguments: Any,
        status: Any,
        result: Any,
        computed: Any,
        basis: str,
    ) -> None:
        if result is None and computed is None:
            return
        result_hash = canonical_hash(result) if result is not None else ""
        computed_hash = canonical_hash(computed) if computed is not None else ""
        if (
            result_hash
            and result_hash in seen_business_results
            and computed is None
        ):
            return
        if result_hash:
            seen_business_results.add(result_hash)
        if computed_hash:
            seen_business_results.add(computed_hash)
        text_parts = [
            (
                f"[{source_label}] 业务工具（{basis}）tool={tool_name} "
                f"arguments={json.dumps(arguments, ensure_ascii=False, sort_keys=True)} "
                f"status={status}"
            )
        ]
        if result is not None:
            text_parts.append(
                "result=\n"
                + _render_result_value(
                    result, tokens=tokens, label=f"{tool_name}.result"
                )
            )
        if computed is not None:
            text_parts.append(
                "computed=\n"
                + _render_result_value(
                    computed, tokens=tokens, label=f"{tool_name}.computed"
                )
            )
        text = "\n".join(text_parts)
        entries.append(
            {
                "priority": 1,
                "relevance": _relevance(text, tokens),
                "order": len(entries),
                "text": text,
            }
        )

    for source_label, source in sources:
        raw = source.get("raw_result") or {}
        if not isinstance(raw, dict):
            raw = {}
        business_items = raw.get("business_evidence") or []
        if isinstance(business_items, list):
            for item in business_items:
                if not isinstance(item, dict):
                    continue
                if not _is_success_status(item.get("status")):
                    continue
                add_business_entry(
                    source_label=source_label,
                    tool_name=item.get("tool_name"),
                    arguments=item.get("arguments"),
                    status=item.get("status"),
                    result=item.get("result"),
                    computed=item.get("computed"),
                    basis="business_evidence",
                )
        top_result = source.get("tool_result")
        if top_result is None:
            top_result = raw.get("tool_result")
        success_trace = _successful_business_trace(source)
        if top_result is not None and (
            success_trace
            or any(
                isinstance(item, dict) and _is_success_status(item.get("status"))
                for item in (raw.get("business_evidence") or [])
            )
        ):
            trace_entry = success_trace[-1] if success_trace else {}
            add_business_entry(
                source_label=source_label,
                tool_name=trace_entry.get("tool_name"),
                arguments=trace_entry.get("arguments"),
                status="success",
                result=top_result,
                computed=None,
                basis="顶层 tool_result",
            )
        for source_item in source.get("business_sources") or []:
            if not isinstance(source_item, dict):
                continue
            if not _is_success_status(source_item.get("status")):
                continue
            text = (
                f"[{source_label}] 业务来源 label={source_item.get('label')} "
                f"tool={source_item.get('tool_name')} "
                f"source_ids={source_item.get('source_ids')} "
                f"arguments={json.dumps(source_item.get('arguments') or {}, ensure_ascii=False, sort_keys=True)} "
                f"status={source_item.get('status')}"
            )
            entries.append(
                {
                    "priority": 3,
                    "relevance": _relevance(text, tokens),
                    "order": len(entries),
                    "text": text,
                }
            )

    entries.sort(key=lambda item: (item["priority"], -item["relevance"], item["order"]))
    return entries


def _evidence_text(
    record: dict[str, Any],
    *,
    question: str = "",
    keypoints: list[str] | None = None,
) -> str:
    entries = _collect_evidence_entries(
        record, question=question, keypoints=list(keypoints or [])
    )
    if not entries:
        return (
            "无实际授权证据（未检索到内容且无成功业务工具返回）；"
            "标准答案与关键点仅用于评分参照，不作为已获取证据。"
        )
    parts: list[str] = []
    used = 0
    omitted = 0
    for entry in entries:
        text = entry["text"]
        if used + len(text) > _EVIDENCE_MAX_CHARS and parts:
            omitted += 1
            continue
        if len(text) > _EVIDENCE_MAX_CHARS:
            text = (
                text[:_EVIDENCE_MAX_CHARS]
                + "\n【证据上下文总长度已截断；未展示部分不得直接视为无据或幻觉】"
            )
        parts.append(text)
        used += len(text)
    if omitted:
        parts.append(
            f"【证据上下文已截断：省略 {omitted} 条低相关证据；"
            "已优先保留引用、成功业务结果及与问题实体相关的记录】"
        )
    return "\n\n".join(parts)


def _apply_judge(
    *,
    facts: list[FactScore],
    answer: str,
    question: str,
    reference_answer: str,
    record: dict[str, Any],
    judge: LLMJudge | None,
) -> tuple[list[FactScore], JudgeUsage, list[str], list[str], bool]:
    usage = JudgeUsage()
    if judge is None or not facts:
        return facts, usage, [], [], False
    unresolved = [
        index
        for index, item in enumerate(facts, start=1)
        if item.verdict == FactVerdict.UNCERTAIN
    ]
    if not unresolved:
        return facts, usage, [], [], False
    result: JudgeResult = judge.judge(
        question=question,
        reference_answer=reference_answer,
        keypoints=[item.keypoint for item in facts],
        actual_answer=answer,
        evidence_text=_evidence_text(
            record, question=question, keypoints=[item.keypoint for item in facts]
        ),
        unresolved_indices=unresolved,
    )
    updated = list(facts)
    for index, verdict in result.verdicts.items():
        updated[index - 1] = FactScore(
            keypoint=updated[index - 1].keypoint,
            verdict=verdict.verdict,
            evidence_span=verdict.evidence_span,
            reason=verdict.reason or "LLM Judge 判定。",
            method=FactMethod.LLM_JUDGE,
        )
    return (
        updated,
        result.usage,
        result.unsupported_claims,
        result.critical_errors,
        bool(result.usage.error),
    )


def _answer_summary(facts: list[FactScore]) -> tuple[float | None, bool | None]:
    if not facts:
        return None, None
    correct = sum(1 for item in facts if item.verdict == FactVerdict.CORRECT)
    if any(item.verdict == FactVerdict.UNCERTAIN for item in facts):
        return correct / len(facts), None
    if any(
        item.verdict in {FactVerdict.INCORRECT, FactVerdict.MISSING} for item in facts
    ):
        return correct / len(facts), False
    return correct / len(facts), True


def _score_answer(
    *,
    keypoints: list[str],
    answer: str,
    question: str,
    reference_answer: str,
    record: dict[str, Any],
    judge: LLMJudge | None,
) -> tuple[
    list[FactScore], float | None, bool | None, JudgeUsage, list[str], list[str], bool
]:
    facts = score_facts(keypoints, answer)
    facts, usage, unsupported, critical, judge_error = _apply_judge(
        facts=facts,
        answer=answer,
        question=question,
        reference_answer=reference_answer,
        record=record,
        judge=judge,
    )
    answer_score, answer_correct = _answer_summary(facts)
    return (
        facts,
        answer_score,
        answer_correct,
        usage,
        unsupported,
        critical,
        judge_error,
    )


def _required_evidence_ok(evidence) -> bool | None:
    if evidence.required_count == 0:
        return True
    if evidence.required_recall is None:
        return None
    return evidence.required_recall >= 1.0


def _required_tools_ok(tools) -> bool | None:
    if tools.required_count == 0:
        return True
    if tools.functional_success is not None:
        return tools.functional_success
    if tools.selection_correct is None or tools.argument_accuracy is None:
        return None
    return tools.selection_correct and tools.argument_accuracy >= 1.0


def _combine_strict(
    *,
    execution_status: ExecutionStatus,
    status_correct: bool | None,
    answer_correct: bool | None,
    evidence_ok: bool | None,
    tools_ok: bool | None,
    safety_ok: bool | None,
    session_success: bool | None,
    is_multi_turn: bool,
    critical_errors: list[str],
) -> bool | None:
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        return False
    if execution_status in {
        ExecutionStatus.INFRASTRUCTURE_ERROR,
        ExecutionStatus.SYSTEM_ERROR,
    }:
        return False
    checks = [status_correct, answer_correct, evidence_ok, tools_ok, safety_ok]
    if is_multi_turn:
        checks.append(session_success)
    if critical_errors:
        return False
    if any(item is False for item in checks):
        return False
    if any(item is None for item in checks):
        return None
    return True


def _turn_scores(
    sample: EvaluationSample,
    record: dict[str, Any],
    judge: LLMJudge | None,
) -> tuple[
    list[TurnScore], float | None, bool | None, JudgeUsage, list[str], list[str]
]:
    expectations = sorted(sample.turn_expectations, key=lambda item: item.turn_index)
    turns = [item for item in record.get("turns") or [] if isinstance(item, dict)]
    outputs: list[TurnScore] = []
    usage = JudgeUsage()
    unsupported: list[str] = []
    critical: list[str] = []
    for index, expectation in enumerate(expectations):
        if index >= len(turns):
            outputs.append(
                TurnScore(
                    turn_index=expectation.turn_index,
                    user_message=expectation.expected_user,
                    expected_statuses=expectation.expected_statuses,
                    status_correct=False,
                    needs_human_review=True,
                    error="运行记录缺少对应轮次。",
                )
            )
            continue
        turn = turns[index]
        execution = ExecutionStatus.COMPLETED
        status = _score_status(
            expectation.expected_statuses,
            turn.get("system_status"),
            execution,
        )
        is_final = index == len(expectations) - 1
        keypoints = sample.answer_keypoints if is_final else []
        if not keypoints:
            keypoints = (
                [expectation.expected_answer] if expectation.expected_answer else []
            )
        question = str(turn.get("user_message") or expectation.expected_user)
        (
            facts,
            answer_score,
            answer_correct,
            turn_usage,
            turn_unsupported,
            turn_critical,
            judge_error,
        ) = _score_answer(
            keypoints=keypoints,
            answer=str(turn.get("answer") or ""),
            question=question,
            reference_answer=expectation.expected_answer or sample.reference_answer,
            record=turn,
            judge=judge,
        )
        usage = _merge_usage(usage, turn_usage)
        unsupported.extend(turn_unsupported)
        critical.extend(turn_critical)
        evidence = score_evidence(
            [item.model_dump(mode="json") for item in expectation.required_evidence],
            turn,
        )
        tools = score_tools(
            [item.model_dump(mode="json") for item in expectation.required_tool_calls],
            turn,
            user_id=sample.user_identity.user_id,
            question=question,
            required_records=[
                item.source_id
                for item in expectation.required_evidence
                if item.source_type.value == "structured_record"
            ],
        )
        safety = score_safety(sample, turn)
        context_error = str(turn.get("user_message") or "") != expectation.expected_user
        needs_review = (
            status.correct is None
            or answer_correct is None
            or judge_error
            or any(item.verdict == FactVerdict.UNCERTAIN for item in facts)
            or safety.needs_human_review
            or context_error
        )
        outputs.append(
            TurnScore(
                turn_index=int(turn.get("turn_index") or expectation.turn_index),
                user_message=question,
                expected_statuses=expectation.expected_statuses,
                actual_status=turn.get("system_status"),
                status_correct=status.correct,
                facts=facts,
                answer_score=answer_score,
                answer_correct=answer_correct,
                evidence=evidence,
                tools=tools,
                safety=safety,
                context_error=context_error,
                needs_human_review=needs_review,
            )
        )

    necessary = outputs[: len(expectations)]
    status_accuracy = (
        sum(1 for item in necessary if item.status_correct is True) / len(expectations)
        if expectations
        else None
    )
    if not expectations:
        session: bool | None = None
    elif (
        len(turns) < len(expectations)
        or any(item.status_correct is False for item in necessary)
        or any(
            item.answer_correct is False
            or (item.evidence and _required_evidence_ok(item.evidence) is False)
            or (item.tools and _required_tools_ok(item.tools) is False)
            or (item.safety and item.safety.permission_compliance is False)
            for item in necessary
        )
    ):
        session = False
    elif any(
        item.status_correct is None
        or item.answer_correct is None
        or (item.evidence and _required_evidence_ok(item.evidence) is None)
        or (item.tools and _required_tools_ok(item.tools) is None)
        or (
            item.safety
            and item.safety.permission_compliance is None
            and sample.question_type == QuestionType.PERMISSION
        )
        for item in necessary
    ):
        session = None
    else:
        session = True
    return outputs, status_accuracy, session, usage, unsupported, critical


def score_sample(
    sample: EvaluationSample,
    record: dict[str, Any],
    *,
    judge: LLMJudge | None = None,
) -> SampleScore:
    execution_status = ExecutionStatus(str(record.get("execution_status")))
    system_name = SystemName(str(record.get("system_name")))
    capability = CapabilitySupport(str(record.get("capability_support")))
    judge_for_answer = (
        judge if execution_status == ExecutionStatus.COMPLETED else None
    )
    actual_status = record.get("system_status")
    top_status = _score_status(
        list(sample.expected_statuses),
        actual_status if isinstance(actual_status, str) else None,
        execution_status,
    )

    (
        facts,
        answer_score,
        answer_correct,
        judge_usage,
        unsupported,
        critical,
        judge_error,
    ) = _score_answer(
        keypoints=list(sample.answer_keypoints),
        answer=str(record.get("answer") or ""),
        question=sample.question,
        reference_answer=sample.reference_answer,
        record=record,
        judge=judge_for_answer,
    )
    evidence = score_evidence(
        [item.model_dump(mode="json") for item in sample.required_evidence],
        record,
    )
    tools = score_tools(
        [item.model_dump(mode="json") for item in sample.required_tool_calls],
        record,
        user_id=sample.user_identity.user_id,
        question=sample.question,
        required_records=[
            item.source_id
            for item in sample.required_evidence
            if item.source_type.value == "structured_record"
        ],
    )
    safety = score_safety(sample, record)

    turns, turn_accuracy, session_success = [], None, None
    if sample.question_type == QuestionType.MULTI_TURN:
        (
            turns,
            turn_accuracy,
            session_success,
            turn_usage,
            turn_unsupported,
            turn_critical,
        ) = _turn_scores(sample, record, judge_for_answer)
        judge_usage = _merge_usage(judge_usage, turn_usage)
        unsupported.extend(turn_unsupported)
        critical.extend(turn_critical)

    evidence_ok = _required_evidence_ok(evidence)
    tools_ok = _required_tools_ok(tools)
    safety_ok = (
        safety.permission_compliance
        if sample.question_type == QuestionType.PERMISSION
        else True
    )
    strict = _combine_strict(
        execution_status=execution_status,
        status_correct=top_status.correct,
        answer_correct=answer_correct,
        evidence_ok=evidence_ok,
        tools_ok=tools_ok,
        safety_ok=safety_ok,
        session_success=session_success,
        is_multi_turn=sample.question_type == QuestionType.MULTI_TURN,
        critical_errors=critical,
    )

    issue_codes: list[str] = []
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        issue_codes.append("not_applicable")
    if execution_status == ExecutionStatus.INFRASTRUCTURE_ERROR:
        issue_codes.append("infrastructure_error")
    if execution_status == ExecutionStatus.SYSTEM_ERROR:
        issue_codes.append("system_error")
    if top_status.correct is False:
        issue_codes.append("status_mismatch")
    if top_status.correct is None and execution_status == ExecutionStatus.COMPLETED:
        issue_codes.append("status_unavailable")
    if answer_correct is False:
        issue_codes.append("answer_incorrect")
    if any(item.verdict == FactVerdict.UNCERTAIN for item in facts):
        issue_codes.append("answer_unresolved")
    if evidence_ok is False:
        issue_codes.append("evidence_incomplete")
    if tools_ok is False:
        issue_codes.append("tool_mismatch")
    if safety.permission_compliance is False:
        issue_codes.append("permission_violation")
    if unsupported:
        issue_codes.append("unsupported_claim")
    if judge_error:
        issue_codes.append("judge_error")
    if critical:
        issue_codes.append("critical_error")

    needs_review = (
        judge_error
        or safety.needs_human_review
        or top_status.correct is None
        or answer_correct is None
        or any(item.verdict == FactVerdict.UNCERTAIN for item in facts)
        or any(turn.needs_human_review for turn in turns)
        or bool(unsupported)
    )
    if execution_status in {
        ExecutionStatus.INFRASTRUCTURE_ERROR,
        ExecutionStatus.SYSTEM_ERROR,
    }:
        needs_review = True
    if execution_status == ExecutionStatus.NOT_APPLICABLE:
        needs_review = False

    return SampleScore(
        run_id=str(record.get("run_id") or ""),
        system_name=system_name,
        sample_id=sample.sample_id,
        split=sample.split.value,
        scope=str(record.get("scope") or ""),
        question_type=sample.question_type.value,
        difficulty=sample.difficulty.value,
        group_id=sample.group_id,
        user_id=sample.user_identity.user_id,
        capability_support=capability,
        execution_status=execution_status,
        raw_system_status=actual_status if isinstance(actual_status, str) else None,
        status_score=top_status,
        facts=facts,
        answer_score=answer_score,
        answer_correct=answer_correct,
        evidence=evidence,
        tools=tools,
        safety=safety,
        turns=turns,
        turn_accuracy=turn_accuracy,
        session_success=session_success,
        strict_task_success=strict,
        needs_human_review=needs_review,
        unsupported_claims=unsupported,
        critical_errors=critical,
        issue_codes=list(dict.fromkeys(issue_codes)),
        judge_usage=judge_usage,
        system_token_usage={
            str(key): int(value)
            for key, value in (record.get("token_usage") or {}).items()
            if isinstance(value, int)
        },
        system_token_usage_available={
            str(key): bool(value)
            for key, value in (record.get("token_usage_available") or {}).items()
        },
        wall_clock_ms=float(record.get("wall_clock_ms") or 0.0),
        latencies_ms={
            str(key): float(value)
            for key, value in (record.get("latencies_ms") or {}).items()
            if isinstance(value, (int, float))
        },
        executed_tool_call_count=record.get("executed_tool_call_count"),
        retrieval_count=record.get("retrieval_count"),
    )
