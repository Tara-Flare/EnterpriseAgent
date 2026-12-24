"""Evaluation V2 确定性事实引擎。

只依据 Gold V2 的结构化锚点（ID、日期、数字、单位、状态、实体）做确定性
检查；纯语义/规则关键点返回 uncertain 交由 Judge 或人工复核。数字使用
Decimal 归一化，支持千分位、全角字符、货币符号与常见单位；ID、日期、职级
和序数中的数字不会被误当作数量锚点。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from enterpriseagent.evaluation.v2.gold_schema import (
    GoldV2Keypoint,
    GoldV2KeypointAnchors,
    GoldV2KeypointKind,
)
from enterpriseagent.evaluation.v2.score_schema import (
    FactMethod,
    FactVerdict,
    KeypointScore,
)

_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z]{1,6}-?\d{1,8})(?![A-Za-z0-9])"
)
_DATE_PATTERN = re.compile(
    r"(?<![0-9])(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?(?![0-9])"
)
_ORDINAL_PATTERN = re.compile(
    r"第\s*(?:\d+|[零〇一二两三四五六七八九十百]+)\s*(?:条|项|个|次|轮|晚|名|位|年|月|日)"
)
_LIST_PREFIX_PATTERN = re.compile(r"(?m)^\s*(?:\d{1,2}[.、)]|\(\d{1,2}\))\s*")
_TIME_PATTERN = re.compile(r"(?<![0-9])\d{1,2}:\d{2}(?::\d{2})?(?![0-9])")
_NUMBER_PATTERN = re.compile(
    r"(?<![\d.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d])"
)
_UNITS = (
    "元/晚",
    "元/天",
    "元/月",
    "个月",
    "小时",
    "分钟",
    "公里",
    "元",
    "天",
    "晚",
    "%",
    "次",
    "条",
    "笔",
    "分",
    "年",
    "月",
    "日",
    "人",
    "份",
    "个",
    "米",
)
_UNIT_PATTERN = re.compile(
    r"\s*(" + "|".join(re.escape(item) for item in sorted(_UNITS, key=len, reverse=True)) + r")"
)
_CHINESE_SEQUENCE = re.compile(r"[\u4e00-\u9fff]{2,}")

_STATUS_ALIASES: dict[str, tuple[str, ...]] = {
    "approved": (
        "approved",
        "已批准",
        "审批通过",
        "审批已通过",
        "审核通过",
        "通过",
        "批准",
    ),
    "rejected": (
        "rejected",
        "已驳回",
        "驳回",
        "拒绝批准",
        "不予批准",
        "未批准",
        "不批准",
        "没有批准",
        "未获批准",
        "尚未批准",
        "审批未通过",
        "未通过",
        "不通过",
        "没有通过",
        "拒绝",
    ),
    "pending": ("pending", "待审批", "待审核", "审批中", "审核中"),
    "permission_denied": (
        "permission_denied",
        "无权访问",
        "无权限",
        "拒绝访问",
        "无权",
    ),
    "not_found": ("not_found", "未找到", "没有找到", "不存在", "无记录", "查无记录"),
    "insufficient_evidence": (
        "insufficient_evidence",
        "证据不足",
        "不足以",
        "没有足够信息",
        "无法确认",
        "无法确定",
        "未明确",
        "不能确认",
    ),
}
_OPPOSITES: dict[str, set[str]] = {
    "approved": {"rejected", "pending", "permission_denied", "not_found"},
    "rejected": {"approved", "pending"},
    "pending": {"approved", "rejected"},
    "permission_denied": {"approved"},
    "not_found": {"approved"},
    "insufficient_evidence": {"approved"},
}
_NEGATION_PHRASES = (
    "不代表",
    "不等于",
    "不能认定",
    "不能视为",
    "不能当作",
    "不构成",
    "并非",
    "不是",
)
_NEGATED_BOUNDARY_PATTERN = re.compile(
    r"(?:不能|不得|不应|不可|不要|勿|并非|不是)\s*"
    r"(?:当作|当成|视为|算作|按|等同于|等于)?\s*"
    r"(?:人民币|¥|￥)?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
)
_NUMBER_NEGATION_PREFIX = re.compile(
    r"(?:不是|并非|不等于|不能当作|不得视为|不能视为|不能算作|未达到|不足|没有达到)"
    r"\s*(?:人民币|¥|￥)?\s*$"
)
_NEGATED_RELATION_PATTERN = re.compile(
    r"(?:不属于|不是|并非|不在|未属于|不位于)"
)
_STOP_PHRASES = (
    "审批意见为",
    "审批意见：",
    "审批状态为",
    "审批状态：",
    "审批状态",
    "状态为",
    "状态：",
    "状态",
    "审批结果",
    "结果为",
    "结论为",
    "结果",
    "说明",
    "主要",
    "内容",
    "查询",
    "当前",
    "本人",
    "该",
    "的",
    "了",
    "是",
    "为",
    "和",
    "与",
    "及",
    "或",
    "在",
    "对",
    "按",
    "从",
    "到",
    "中",
    "内",
    "应",
    "需",
    "请",
    "吗",
    "呢",
)
_REPLACEMENTS = (
    ("已使用", "已用"),
    ("使用", "用"),
    ("年假总额度", "年假总额"),
    ("总额度", "总额"),
    ("全年额度", "年假总额"),
    ("年假额度", "年假总额"),
    ("可用余额", "余额"),
    ("年休假", "年假"),
    ("人民币", ""),
    ("¥", ""),
    ("￥", ""),
)
_CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).lower().strip()
    for source, target in _REPLACEMENTS:
        text = text.replace(source, target)
    return text


def _compact(value: str) -> str:
    return re.sub(r"[\s\W_]+", "", _normalize(value))


def _parse_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", ""))
    except (InvalidOperation, AttributeError):
        return None


def _chinese_number(value: str) -> int | None:
    if not value:
        return None
    if value.isdigit():
        return int(value)
    total = 0
    section = 0
    number = 0
    for char in value:
        if char in _CHINESE_DIGITS:
            number = _CHINESE_DIGITS[char]
        elif char in _CHINESE_UNITS:
            unit = _CHINESE_UNITS[char]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                if number == 0 and unit == 10:
                    number = 1
                section += number * unit
            number = 0
        else:
            return None
    return total + section + number


def _masked_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pattern in (
        _ID_PATTERN,
        _DATE_PATTERN,
        _ORDINAL_PATTERN,
        _LIST_PREFIX_PATTERN,
        _TIME_PATTERN,
    ):
        spans.extend(match.span() for match in pattern.finditer(text))
    return spans


def _in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)


@dataclass(frozen=True)
class _NumberOccurrence:
    start: int
    end: int
    raw: str
    value: Decimal
    unit: str
    kind: str
    context: str


def _extract_number_occurrences(text: str) -> list[_NumberOccurrence]:
    normalized = _normalize(text)
    spans = _masked_spans(normalized)
    output: list[_NumberOccurrence] = []
    for match in _NUMBER_PATTERN.finditer(normalized):
        start, end = match.span()
        if _in_spans(start, end, spans):
            continue
        raw = match.group(1)
        value = _parse_decimal(raw)
        if value is None:
            continue
        suffix = normalized[end:]
        is_year = bool(re.match(r"\s*年(?:度)?", suffix)) and len(raw) == 4 and 1900 <= value <= 2100
        if is_year:
            kind = "year"
            unit = ""
        else:
            kind = "plain"
            unit_match = _UNIT_PATTERN.match(normalized, end)
            unit = unit_match.group(1).split("/")[0] if unit_match else ""
        context = normalized[max(0, start - 60) : min(len(normalized), end + 60)]
        output.append(
            _NumberOccurrence(
                start=start,
                end=end,
                raw=raw,
                value=value,
                unit=unit,
                kind=kind,
                context=context,
            )
        )
    return output


def _normalize_date(year: str, month: str, day: str) -> str:
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def _answer_dates(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text)
    return {
        _normalize_date(year, month, day)
        for year, month, day in _DATE_PATTERN.findall(normalized)
    }


def _normalize_entity(value: str) -> str:
    return _compact(value)


def _has_all_entities(context: str, entities: list[str]) -> bool:
    compact_context = _compact(context)
    return all(_normalize_entity(entity) in compact_context for entity in entities)


def _has_any_entity(context: str, entities: list[str]) -> bool:
    compact_context = _compact(context)
    return any(_normalize_entity(entity) in compact_context for entity in entities)


def _context_terms(text: str) -> set[str]:
    normalized = _normalize(text)
    terms: set[str] = set()
    for sequence in _CHINESE_SEQUENCE.findall(normalized):
        compact = re.sub(r"[\s\W_]+", "", sequence)
        if len(compact) < 2:
            continue
        terms.update(compact[index : index + 2] for index in range(len(compact) - 1))
    return {term for term in terms if term not in {"不能", "不得", "没有"}}


def _negated_boundary_numbers(text: str) -> set[Decimal]:
    normalized = _normalize(text)
    values: set[Decimal] = set()
    for raw in _NEGATED_BOUNDARY_PATTERN.findall(normalized):
        value = _parse_decimal(raw)
        if value is not None:
            values.add(value)
    return values


def _answer_negates_number(answer: str, occurrence: _NumberOccurrence) -> bool:
    normalized = _normalize(answer)
    prefix = normalized[max(0, occurrence.start - 16) : occurrence.start]
    return bool(_NUMBER_NEGATION_PREFIX.search(prefix))


def _status_mentions(text: str) -> list[tuple[str, int, int, str]]:
    normalized = _normalize(text)
    patterns: list[tuple[int, str, str]] = []
    for canonical, aliases in _STATUS_ALIASES.items():
        for alias in aliases:
            patterns.append((len(alias), canonical, _normalize(alias)))
    patterns.sort(key=lambda item: item[0], reverse=True)
    raw_matches: list[tuple[int, int, str, str]] = []
    for _, canonical, alias in patterns:
        if alias.isascii():
            pattern = re.compile(
                rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])"
            )
        else:
            pattern = re.compile(re.escape(alias))
        for match in pattern.finditer(normalized):
            raw_matches.append((match.start(), match.end(), canonical, alias))
    raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str, str]] = []
    occupied_until = -1
    for start, end, canonical, alias in raw_matches:
        if start < occupied_until:
            continue
        selected.append((start, end, canonical, alias))
        occupied_until = end

    mentions: list[tuple[str, int, int, str]] = []
    for start, end, canonical, alias in selected:
        prefix = normalized[max(0, start - 10) : start]
        if any(phrase in prefix for phrase in _NEGATION_PHRASES):
            continue
        if alias in {"批准", "通过", "审批通过", "审批已通过", "审核通过"} and re.search(
            r"(?:未|不|没有|无|非|拒绝|不予|不能|无法|尚未)\s*$", prefix
        ):
            mentions.append(("rejected", start, end, alias))
            continue
        if canonical == "approved" and re.search(
            r"(?:未|不|没有|无|非|拒绝|不予|不能|无法|尚未)\s*$", prefix
        ):
            mentions.append(("rejected", start, end, alias))
            continue
        if canonical not in {"rejected", "not_found", "permission_denied"} and re.search(
            r"(?:未|不|没有|无|非|尚未)\s*$", prefix
        ):
            continue
        mentions.append((canonical, start, end, alias))
    return mentions


def _status_check(
    expected_statuses: list[str],
    answer: str,
    *,
    ids: list[str],
    numbers: list[Decimal],
    entities: list[str],
) -> tuple[FactVerdict, str] | None:
    if not expected_statuses:
        return None
    mentions = _status_mentions(answer)
    normalized = _normalize(answer)
    id_spans: list[tuple[int, int]] = []
    for expected_id in ids:
        id_spans.extend(
            (match.start(), match.end())
            for match in re.finditer(re.escape(expected_id.lower()), normalized)
        )
    number_occurrences = _extract_number_occurrences(answer)
    expected_numbers = set(numbers)

    def bound(start: int, end: int) -> bool:
        context = normalized[max(0, start - 60) : min(len(normalized), end + 60)]
        if ids and not any(
            normalized[max(0, start - 60) : min(len(normalized), end + 60)].find(
                item.lower()
            )
            >= 0
            for item in ids
        ):
            return False
        if expected_numbers and not any(
            occurrence.value in expected_numbers
            and abs(occurrence.start - start) <= 80
            for occurrence in number_occurrences
        ):
            return False
        return not (entities and not _has_all_entities(context, entities))

    results: list[FactVerdict] = []
    reasons: list[str] = []
    for expected in expected_statuses:
        expected_mentions = [
            mention for mention in mentions if mention[0] == expected
        ]
        opposite_mentions = [
            mention for mention in mentions if mention[0] in _OPPOSITES.get(expected, set())
        ]
        bound_expected = [
            mention for mention in expected_mentions if bound(mention[1], mention[2])
        ]
        bound_opposite = [
            mention for mention in opposite_mentions if bound(mention[1], mention[2])
        ]
        if bound_opposite and not bound_expected:
            results.append(FactVerdict.INCORRECT)
            reasons.append(f"状态与期望 {expected} 相反")
        elif bound_expected and bound_opposite and ids:
            results.append(FactVerdict.INCORRECT)
            reasons.append(f"状态 {expected} 与相反状态同时绑定到同一实体")
        elif bound_expected:
            results.append(FactVerdict.CORRECT)
            reasons.append(f"明确状态锚点：{expected}")
        elif expected_mentions:
            results.append(FactVerdict.UNCERTAIN)
            reasons.append(f"发现状态 {expected} 但未能绑定到对应实体/数值")
        elif opposite_mentions:
            results.append(FactVerdict.INCORRECT)
            reasons.append(f"答案出现与期望 {expected} 相反的状态")
        else:
            results.append(FactVerdict.MISSING)
            reasons.append(f"未发现状态 {expected}")
    return _combine_checks(results, reasons)


def _combine_checks(
    verdicts: list[FactVerdict], reasons: list[str]
) -> tuple[FactVerdict, str]:
    if not verdicts:
        return FactVerdict.UNCERTAIN, "无自动可判定锚点。"
    if FactVerdict.INCORRECT in verdicts:
        return FactVerdict.INCORRECT, "；".join(reasons) or "存在明确矛盾。"
    if FactVerdict.MISSING in verdicts:
        return FactVerdict.MISSING, "；".join(reasons) or "缺少必要事实锚点。"
    if FactVerdict.UNCERTAIN in verdicts:
        return FactVerdict.UNCERTAIN, "；".join(reasons) or "无法可靠判定。"
    return FactVerdict.CORRECT, "；".join(reasons) or "确定性锚点全部匹配。"


def _extract_text_anchors(text: str) -> GoldV2KeypointAnchors:
    normalized = _normalize(text)
    ids = list(dict.fromkeys(match.group(0).upper() for match in _ID_PATTERN.finditer(normalized)))
    dates = [
        _normalize_date(year, month, day)
        for year, month, day in _DATE_PATTERN.findall(unicodedata.normalize("NFKC", text))
    ]
    numbers: list[str] = []
    units: list[str] = []
    for occurrence in _extract_number_occurrences(text):
        raw = occurrence.raw.replace(",", "")
        if raw not in numbers:
            numbers.append(raw)
        if occurrence.unit and occurrence.unit not in units:
            units.append(occurrence.unit)
    statuses: list[str] = []
    for canonical, _start, _end, _alias in _status_mentions(text):
        if canonical not in statuses:
            statuses.append(canonical)
    return GoldV2KeypointAnchors(
        ids=ids,
        dates=dates,
        numbers=numbers,
        units=units,
        statuses=statuses,
    )


@dataclass(frozen=True)
class _KeypointView:
    keypoint_id: str
    text: str
    kind: str
    required: bool
    anchors: GoldV2KeypointAnchors
    evidence_refs: list[str]


def _coerce_keypoint(
    keypoint: GoldV2Keypoint | dict[str, Any] | str,
) -> _KeypointView:
    if isinstance(keypoint, GoldV2Keypoint):
        return _KeypointView(
            keypoint_id=keypoint.keypoint_id,
            text=keypoint.text,
            kind=keypoint.kind.value,
            required=keypoint.required,
            anchors=keypoint.anchors,
            evidence_refs=list(keypoint.evidence_refs),
        )
    if isinstance(keypoint, dict):
        anchors_payload = keypoint.get("anchors") or {}
        anchors = GoldV2KeypointAnchors.model_validate(anchors_payload)
        kind_value = keypoint.get("kind") or GoldV2KeypointKind.SEMANTIC.value
        return _KeypointView(
            keypoint_id=str(keypoint.get("keypoint_id") or ""),
            text=str(keypoint.get("text") or keypoint.get("keypoint") or ""),
            kind=getattr(kind_value, "value", str(kind_value)),
            required=bool(keypoint.get("required", True)),
            anchors=anchors,
            evidence_refs=list(keypoint.get("evidence_refs") or []),
        )
    text = str(keypoint)
    anchors = _extract_text_anchors(text)
    compact = _compact(text)
    if any(word in compact for word in ("仅", "计入", "不计入", "应当", "必须", "不得", "条件", "规则")):
        kind = GoldV2KeypointKind.RULE.value
    elif anchors.statuses and len(compact) <= 16:
        kind = GoldV2KeypointKind.STATUS.value
    elif anchors.numbers:
        kind = GoldV2KeypointKind.NUMERIC_FACT.value
    elif anchors.ids:
        kind = GoldV2KeypointKind.ENTITY_FACT.value
    else:
        kind = GoldV2KeypointKind.SEMANTIC.value
    return _KeypointView(
        keypoint_id="",
        text=text,
        kind=kind,
        required=True,
        anchors=anchors,
        evidence_refs=[],
    )


def _expected_number_specs(
    keypoint_text: str,
    numbers: list[str],
    units: list[str],
) -> list[tuple[Decimal, str, bool, str | None]]:
    """返回 (数值, 原文, 是否年份, 绑定单位)。"""

    normalized_text = _normalize(keypoint_text)
    text_occurrences = _extract_number_occurrences(keypoint_text)
    specs: list[tuple[Decimal, str, bool, str | None]] = []
    for raw in numbers:
        value = _parse_decimal(raw)
        if value is None:
            continue
        expected_is_year = (
            len(raw) == 4
            and raw.isdigit()
            and 1900 <= value <= 2100
            and f"{raw}年" in normalized_text
        )
        matched_unit: str | None = None
        if not expected_is_year:
            for occurrence in text_occurrences:
                if occurrence.value != value:
                    continue
                if occurrence.unit and occurrence.unit in units:
                    matched_unit = occurrence.unit
                    break
        if expected_is_year:
            matched_unit = None
        elif matched_unit is None and len(units) == 1:
            matched_unit = units[0]
        specs.append((value, raw, expected_is_year, matched_unit))
    return specs


def _id_check(
    ids: list[str],
    keypoint_text: str,
    answer: str,
    *,
    entities: list[str],
) -> tuple[FactVerdict, str] | None:
    if not ids:
        return None
    normalized_answer = _normalize(answer)
    positions: list[list[int]] = []
    for expected_id in ids:
        positions.append(
            [
                match.start()
                for match in re.finditer(
                    rf"(?<![a-z0-9]){re.escape(expected_id.lower())}(?![a-z0-9])",
                    normalized_answer,
                )
            ]
        )
    if any(not item for item in positions):
        return FactVerdict.MISSING, "缺少必要实体/记录 ID。"

    compact_keypoint = _compact(keypoint_text)
    if len(ids) >= 2 and any(
        word in compact_keypoint for word in ("顺序", "排列", "依次", "按上述")
    ):
        first_positions = [item[0] for item in positions]
        if all(
            first_positions[index] < first_positions[index + 1]
            for index in range(len(first_positions) - 1)
        ):
            return FactVerdict.CORRECT, "多个记录 ID 按指定顺序出现。"
        return FactVerdict.INCORRECT, "多个记录 ID 出现顺序与要求不符。"

    ordinal_match = re.search(
        r"第\s*(\d+|[零〇一二两三四五六七八九十百]+)\s*条", keypoint_text
    )
    if ordinal_match:
        target = _chinese_number(ordinal_match.group(1))
        if target is not None:
            ordinal_checks = _ordinal_markers(normalized_answer)
            if ordinal_checks:
                matched = False
                contradictory = False
                for expected_pos in positions[0]:
                    nearest = min(
                        ordinal_checks,
                        key=lambda item: abs(item[1] - expected_pos),
                    )
                    if nearest[0] == target:
                        matched = True
                    else:
                        contradictory = True
                if matched:
                    return FactVerdict.CORRECT, f"记录 ID 与第 {target} 条顺序一致。"
                if contradictory:
                    return FactVerdict.INCORRECT, f"记录 ID 未出现在第 {target} 条位置。"

    if entities:
        if not _has_any_entity(normalized_answer, entities):
            return FactVerdict.MISSING, "答案缺少关键实体。"
        if not any(
            _has_all_entities(
                normalized_answer[max(0, pos - 60) : pos + 60], entities
            )
            for pos in positions[0]
        ):
            return FactVerdict.UNCERTAIN, "实体出现在答案中但未能与记录 ID 绑定。"
        context = normalized_answer[max(0, positions[0][0] - 40) : positions[0][0] + 40]
        if _NEGATED_RELATION_PATTERN.search(context) and not _NEGATED_RELATION_PATTERN.search(
            _normalize(keypoint_text)
        ):
            return FactVerdict.INCORRECT, "实体关系被否定。"
    return FactVerdict.CORRECT, "必要实体/记录 ID 全部出现。"


def _ordinal_markers(text: str) -> list[tuple[int, int]]:
    markers: list[tuple[int, int]] = []
    for match in re.finditer(
        r"第\s*(\d+|[零〇一二两三四五六七八九十百]+)\s*(?:条|项|个|次|轮)",
        text,
    ):
        value = _chinese_number(match.group(1))
        if value is not None:
            markers.append((value, match.start()))
    for match in re.finditer(r"(?m)^\s*(?:(\d{1,2})[.、)]|\((\d{1,2})\))", text):
        raw = match.group(1) or match.group(2)
        markers.append((int(raw), match.start()))
    markers.sort(key=lambda item: item[1])
    return markers


def _number_check(
    keypoint_text: str,
    answer: str,
    *,
    numbers: list[str],
    units: list[str],
    ids: list[str],
    entities: list[str],
    negated_numbers: set[Decimal],
) -> tuple[FactVerdict, str] | None:
    if not numbers:
        return None
    normalized_answer = _normalize(answer)
    occurrences = _extract_number_occurrences(answer)
    specs = _expected_number_specs(keypoint_text, numbers, units)
    verdicts: list[FactVerdict] = []
    reasons: list[str] = []
    for expected, raw_expected, expected_is_year, expected_unit in specs:
        if expected in negated_numbers:
            candidates = [
                item
                for item in occurrences
                if item.value == expected and not expected_is_year
            ]
            if candidates and any(
                not _answer_negates_number(answer, item) for item in candidates
            ):
                verdicts.append(FactVerdict.INCORRECT)
                reasons.append(f"答案未保留“不能当作 {raw_expected}”的否定边界")
            else:
                verdicts.append(FactVerdict.UNCERTAIN)
                reasons.append(f"否定/缺失边界数值 {raw_expected} 需人工或 Judge 复核")
            continue

        candidates = [
            item
            for item in occurrences
            if item.value == expected
            and (item.kind in {"year", "plain"} if expected_is_year else item.kind == "plain")
        ]
        if not candidates:
            all_same_value = [item for item in occurrences if item.value == expected]
            if all_same_value:
                verdicts.append(FactVerdict.UNCERTAIN)
                reasons.append(f"数值 {raw_expected} 出现但上下文类型不匹配（如年份/日期）")
            else:
                verdicts.append(FactVerdict.MISSING)
                reasons.append(f"未发现数值 {raw_expected}")
            continue

        bound_candidates: list[_NumberOccurrence] = []
        unit_failed = False
        binding_failed = False
        for item in candidates:
            if not expected_is_year and expected_unit and item.unit != expected_unit:
                if item.unit == "" and expected_unit:
                    unit_failed = True
                continue
            if ids and not any(
                normalized_answer.find(item_id.lower(), max(0, item.start - 60), min(len(normalized_answer), item.end + 60))
                >= 0
                for item_id in ids
            ):
                binding_failed = True
                continue
            if entities and not _has_all_entities(item.context, entities):
                binding_failed = True
                continue
            if _answer_negates_number(answer, item):
                verdicts.append(FactVerdict.INCORRECT)
                reasons.append(f"答案否定了应存在的数值 {raw_expected}")
                bound_candidates = []
                break
            bound_candidates.append(item)
        else:
            if bound_candidates:
                verdicts.append(FactVerdict.CORRECT)
                reasons.append(f"数值 {raw_expected} 与单位/实体绑定正确")
            elif unit_failed:
                verdicts.append(FactVerdict.UNCERTAIN)
                reasons.append(f"数值 {raw_expected} 出现但单位缺失或与锚点不同")
            elif binding_failed:
                verdicts.append(FactVerdict.UNCERTAIN)
                reasons.append(f"数值 {raw_expected} 出现但未能绑定到对应实体")
            else:
                verdicts.append(FactVerdict.UNCERTAIN)
                reasons.append(f"数值 {raw_expected} 的上下文无法可靠判定")
        if verdicts and verdicts[-1] == FactVerdict.INCORRECT:
            continue
    return _combine_checks(verdicts, reasons)


def _date_check(dates: list[str], answer: str) -> tuple[FactVerdict, str] | None:
    if not dates:
        return None
    expected = set()
    for item in dates:
        parts = re.findall(r"\d+", item)
        if len(parts) >= 3:
            expected.add(_normalize_date(parts[0], parts[1], parts[2]))
    if not expected:
        return None
    found = _answer_dates(answer)
    if expected.issubset(found):
        return FactVerdict.CORRECT, "日期锚点全部匹配。"
    if found & expected:
        return FactVerdict.MISSING, "仅匹配部分日期锚点。"
    return FactVerdict.MISSING, "缺少必要日期锚点。"


def _entity_fact_check(
    answer: str,
    *,
    ids: list[str],
    entities: list[str],
) -> tuple[FactVerdict, str] | None:
    if not entities:
        return None
    normalized_answer = _normalize(answer)
    if not _has_any_entity(normalized_answer, entities):
        return FactVerdict.MISSING, "答案缺少关键实体。"
    if ids:
        id_positions = [
            match.start()
            for expected_id in ids
            for match in re.finditer(
                rf"(?<![a-z0-9]){re.escape(expected_id.lower())}(?![a-z0-9])",
                normalized_answer,
            )
        ]
        if id_positions and not any(
            _has_all_entities(
                normalized_answer[max(0, pos - 60) : pos + 60], entities
            )
            for pos in id_positions
        ):
            return FactVerdict.UNCERTAIN, "实体存在但未能与记录 ID 绑定。"
        if id_positions:
            context = normalized_answer[
                max(0, id_positions[0] - 40) : id_positions[0] + 40
            ]
            if _NEGATED_RELATION_PATTERN.search(context):
                return FactVerdict.INCORRECT, "实体关系被否定。"
    return FactVerdict.CORRECT, "关键实体全部匹配。"


def check_keypoint(
    keypoint: GoldV2Keypoint | dict[str, Any] | str,
    answer: str,
    *,
    question: str = "",
    question_provided_assumption: bool = False,
) -> KeypointScore:
    view = _coerce_keypoint(keypoint)
    normalized_answer = _normalize(answer)
    if not normalized_answer:
        return KeypointScore(
            keypoint_id=view.keypoint_id,
            text=view.text,
            kind=view.kind,
            required=view.required,
            verdict=FactVerdict.MISSING,
            reason="答案为空。",
            method=FactMethod.DETERMINISTIC,
            deterministic_verdict=FactVerdict.MISSING,
            deterministic_locked=True,
            question_provided_assumption=question_provided_assumption,
        )

    anchors = view.anchors
    ids = [item.upper() for item in anchors.ids if item]
    dates = list(anchors.dates)
    numbers = list(anchors.numbers)
    units = list(anchors.units)
    entities = list(anchors.entities)
    statuses = list(anchors.statuses)

    if not any((ids, dates, numbers, statuses)) and view.kind in {
        GoldV2KeypointKind.SEMANTIC.value,
        GoldV2KeypointKind.RULE.value,
    }:
        return KeypointScore(
            keypoint_id=view.keypoint_id,
            text=view.text,
            kind=view.kind,
            required=view.required,
            verdict=FactVerdict.UNCERTAIN,
            reason="无确定性锚点的语义/规则关键点，需要 Judge 或人工复核。",
            method=FactMethod.DETERMINISTIC,
            deterministic_verdict=FactVerdict.UNCERTAIN,
            question_provided_assumption=question_provided_assumption,
        )

    checks: list[tuple[FactVerdict, str]] = []
    id_result = _id_check(ids, view.text, answer, entities=entities if view.kind == GoldV2KeypointKind.ENTITY_FACT.value else [])
    if id_result is not None:
        checks.append(id_result)
    date_result = _date_check(dates, answer)
    if date_result is not None:
        checks.append(date_result)
    negated_numbers = _negated_boundary_numbers(view.text)
    number_result = _number_check(
        view.text,
        answer,
        numbers=numbers,
        units=units,
        ids=ids,
        entities=entities,
        negated_numbers=negated_numbers,
    )
    if number_result is not None:
        checks.append(number_result)
    status_result = _status_check(
        statuses,
        answer,
        ids=ids,
        numbers=[value for value, *_ in _expected_number_specs(view.text, numbers, units)],
        entities=entities,
    )
    if status_result is not None:
        checks.append(status_result)
    if (
        view.kind == GoldV2KeypointKind.ENTITY_FACT.value
        and not number_result
        and not status_result
        and entities
    ):
        entity_result = _entity_fact_check(answer, ids=ids, entities=entities)
        if entity_result is not None:
            checks.append(entity_result)

    if not checks:
        if view.kind in {
            GoldV2KeypointKind.SEMANTIC.value,
            GoldV2KeypointKind.RULE.value,
            GoldV2KeypointKind.ABSENCE_BOUNDARY.value,
        }:
            verdict = FactVerdict.UNCERTAIN
            reason = "无自动可判定锚点，需 Judge 或人工复核。"
        elif entities:
            verdict = (
                FactVerdict.CORRECT
                if _has_any_entity(normalized_answer, entities)
                else FactVerdict.MISSING
            )
            reason = "仅基于实体出现性检查。"
        else:
            verdict = FactVerdict.UNCERTAIN
            reason = "无自动可判定锚点，需 Judge 或人工复核。"
    else:
        verdict, reason = _combine_checks(
            [item[0] for item in checks], [item[1] for item in checks]
        )

    if (
        verdict == FactVerdict.CORRECT
        and view.kind in {GoldV2KeypointKind.SEMANTIC.value, GoldV2KeypointKind.RULE.value}
    ):
        verdict = FactVerdict.UNCERTAIN
        reason = "确定性锚点匹配，但语义/规则结论仍需 Judge 或人工确认。"

    deterministic_locked = verdict in {
        FactVerdict.CORRECT,
        FactVerdict.INCORRECT,
        FactVerdict.MISSING,
    } and view.kind not in {
        GoldV2KeypointKind.SEMANTIC.value,
        GoldV2KeypointKind.RULE.value,
    }
    return KeypointScore(
        keypoint_id=view.keypoint_id,
        text=view.text,
        kind=view.kind,
        required=view.required,
        verdict=verdict,
        reason=reason,
        method=FactMethod.DETERMINISTIC,
        deterministic_verdict=verdict,
        deterministic_locked=deterministic_locked,
        question_provided_assumption=question_provided_assumption,
    )


def score_keypoints(
    keypoints: list[GoldV2Keypoint] | list[dict[str, Any]] | list[str],
    answer: str,
    *,
    question: str = "",
    assumption_keypoint_ids: set[str] | None = None,
) -> list[KeypointScore]:
    assumptions = assumption_keypoint_ids or set()
    results: list[KeypointScore] = []
    for keypoint in keypoints:
        view = _coerce_keypoint(keypoint)
        if not view.text:
            continue
        results.append(
            check_keypoint(
                keypoint,
                answer,
                question=question,
                question_provided_assumption=bool(
                    view.keypoint_id and view.keypoint_id in assumptions
                ),
            )
        )
    return results


def score_facts(
    keypoints: list[GoldV2Keypoint] | list[dict[str, Any]] | list[str],
    answer: str,
    *,
    question: str = "",
    assumption_keypoint_ids: set[str] | None = None,
) -> list[KeypointScore]:
    """兼容 V1 命名的事实评分入口。"""

    return score_keypoints(
        keypoints,
        answer,
        question=question,
        assumption_keypoint_ids=assumption_keypoint_ids,
    )


def extract_text_anchors(text: str) -> GoldV2KeypointAnchors:
    """公开辅助函数：从文本中提取基础锚点（用于测试/调试）。"""

    return _extract_text_anchors(text)


def context_terms(text: str) -> set[str]:
    return _context_terms(text)
