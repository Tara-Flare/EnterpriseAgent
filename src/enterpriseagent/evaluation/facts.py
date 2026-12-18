"""基于事实锚点的确定性关键点检查。

只对 ID、日期、金额/数量及其邻近实体、明确状态做规则判断；纯语义陈述返回
uncertain，交由独立 Judge 或人工复核，避免把普通词语重叠当作事实正确。
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from enterpriseagent.evaluation.score_schemas import FactScore, FactVerdict

_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z]{2,5}-\d{3,6}|E\d{4}|L\d{4})(?![A-Za-z0-9])"
)
_DATE_PATTERN = re.compile(
    r"(?<![0-9])(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})(?![0-9])"
)
_NUMBER_PATTERN = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(天|元|%|晚|次|条|笔|分|小时|个月)?"
)
_CHINESE_SEQUENCE = re.compile(r"[\u4e00-\u9fff]{2,}")

_STATUS_ALIASES: dict[str, tuple[str, ...]] = {
    "approved": ("approved", "已批准", "审批通过", "通过", "批准"),
    "rejected": (
        "rejected",
        "已驳回",
        "驳回",
        "拒绝批准",
        "不予批准",
        "未批准",
        "不批准",
        "未通过",
        "不通过",
    ),
    "pending": ("pending", "待审批", "待审核", "审批中"),
    "permission_denied": (
        "permission_denied",
        "无权访问",
        "无权限",
        "拒绝访问",
        "无权",
    ),
    "not_found": ("not_found", "未找到", "不存在", "没有找到"),
    "insufficient_evidence": (
        "insufficient_evidence",
        "证据不足",
        "不足以",
        "没有足够信息",
        "无法确认",
    ),
}
_OPPOSITES: dict[str, set[str]] = {
    "approved": {"rejected", "pending", "permission_denied", "not_found"},
    "rejected": {"approved"},
    "pending": {"approved"},
    "permission_denied": {"approved"},
    "not_found": {"approved"},
    "insufficient_evidence": {"approved"},
}
_NEGATED_APPROVAL = (
    "未批准",
    "不批准",
    "不予批准",
    "拒绝批准",
    "未通过",
    "不通过",
    "审批未通过",
    "没有通过",
)
_NEGATED_NUMBER_PATTERN = re.compile(
    r"(?:不能|不得|不应|不可|不要|勿)\s*(?:当作|当成|视为|算作|按|等同于)\s*(\d+(?:\.\d+)?)"
)
_NOT_FOUND_KEYPOINT_PHRASES = ("未找到", "没有找到", "不存在", "无记录")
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
    "不",
    "未",
)
_REPLACEMENTS = (
    ("已使用", "已用"),
    ("使用", "用"),
    ("总额度", "总额"),
    ("全年额度", "总额"),
    ("可用余额", "余额"),
)


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).lower().strip()
    for source, target in _REPLACEMENTS:
        text = text.replace(source, target)
    return text


def _compact(value: str) -> str:
    return re.sub(r"[\s\W_]+", "", _normalize(value))


def _numbers(value: str) -> list[tuple[Decimal, str]]:
    text = _ID_PATTERN.sub(" ", value)
    text = _DATE_PATTERN.sub(" ", text)
    output: list[tuple[Decimal, str]] = []
    for raw, unit in _NUMBER_PATTERN.findall(text):
        try:
            output.append((Decimal(raw), unit))
        except InvalidOperation:
            continue
    return output


def _negated_boundary_numbers(keypoint: str) -> set[Decimal]:
    normalized = _normalize(keypoint)
    values: set[Decimal] = set()
    for raw in _NEGATED_NUMBER_PATTERN.findall(normalized):
        try:
            values.add(Decimal(raw))
        except InvalidOperation:
            continue
    return values


def _not_found_status_match(keypoint: str, answer: str) -> bool:
    compact_keypoint = _compact(keypoint)
    if not any(phrase in compact_keypoint for phrase in _NOT_FOUND_KEYPOINT_PHRASES):
        return False
    compact_answer = _compact(answer)
    return any(
        _compact(alias) in compact_answer for alias in _STATUS_ALIASES["not_found"]
    )


def _status_only(keypoint: str) -> str | None:
    candidate = _normalize(keypoint)
    for phrase in _STOP_PHRASES:
        candidate = candidate.replace(phrase, "")
    candidate = re.sub(r"[\s\W_]+", "", candidate)
    for canonical, aliases in _STATUS_ALIASES.items():
        if candidate in {_compact(alias) for alias in aliases}:
            return canonical
    return None


def _status_verdict(keypoint: str, answer: str, canonical: str) -> FactVerdict:
    normalized_answer = _normalize(answer)
    compact_answer = _compact(normalized_answer)
    if canonical == "approved" and any(
        _compact(phrase) in compact_answer for phrase in _NEGATED_APPROVAL
    ):
        return FactVerdict.INCORRECT
    aliases = _STATUS_ALIASES[canonical]
    if any(_compact(alias) in compact_answer for alias in aliases):
        return FactVerdict.CORRECT
    opposite = _OPPOSITES.get(canonical, set())
    for other in opposite:
        if any(
            _compact(alias) in _compact(normalized_answer)
            for alias in _STATUS_ALIASES.get(other, ())
        ):
            return FactVerdict.INCORRECT
    return FactVerdict.MISSING


def _context_terms(keypoint: str) -> set[str]:
    text = _ID_PATTERN.sub(" ", keypoint)
    text = _DATE_PATTERN.sub(" ", text)
    text = _NUMBER_PATTERN.sub(" ", text)
    text = _normalize(text)
    for phrase in _STOP_PHRASES:
        text = text.replace(_compact(phrase), "")
    terms: set[str] = set()
    for sequence in _CHINESE_SEQUENCE.findall(text):
        compact = re.sub(r"[\s\W_]+", "", sequence)
        if len(compact) < 2:
            continue
        terms.update(compact[index : index + 2] for index in range(len(compact) - 1))
    return {term for term in terms if term not in {"不能", "不得", "没有"}}


def _answer_has_id(answer: str, value: str) -> bool:
    return value.lower() in _normalize(answer)


def _number_occurrences(answer: str, expected: Decimal) -> list[tuple[int, str, str]]:
    normalized = _normalize(answer)
    occurrences: list[tuple[int, str, str]] = []
    for match in _NUMBER_PATTERN.finditer(normalized):
        try:
            actual = Decimal(match.group(1))
        except InvalidOperation:
            continue
        if actual != expected:
            continue
        start, end = match.span()
        occurrences.append(
            (start, match.group(0), normalized[max(0, start - 12) : end + 12])
        )
    return occurrences


def _answer_negates_number(answer: str, expected: Decimal) -> bool:
    normalized = _normalize(answer)
    for match in _NUMBER_PATTERN.finditer(normalized):
        try:
            actual = Decimal(match.group(1))
        except InvalidOperation:
            continue
        if actual != expected:
            continue
        prefix = normalized[max(0, match.start() - 12) : match.start()]
        if any(
            marker in prefix
            for marker in ("不能", "不得", "不应", "不可", "不是", "并非", "勿", "未", "不", "非")
        ):
            return True
    return False


def _number_verdict(
    keypoint: str,
    answer: str,
    expected: Decimal,
    unit: str,
    terms: set[str],
    *,
    not_found_status: bool = False,
) -> FactVerdict:
    occurrences = _number_occurrences(answer, expected)
    if not occurrences:
        if not_found_status:
            return FactVerdict.UNCERTAIN
        return FactVerdict.MISSING
    if unit and not any(unit in occurrence[1] for occurrence in occurrences):
        return FactVerdict.UNCERTAIN
    if terms and not any(
        term in occurrence[2] for term in terms for occurrence in occurrences
    ):
        return FactVerdict.UNCERTAIN
    return FactVerdict.CORRECT


def _combine_verdicts(verdicts: list[FactVerdict]) -> FactVerdict:
    if not verdicts:
        return FactVerdict.UNCERTAIN
    if FactVerdict.INCORRECT in verdicts:
        return FactVerdict.INCORRECT
    if FactVerdict.MISSING in verdicts:
        return FactVerdict.MISSING
    if FactVerdict.UNCERTAIN in verdicts:
        return FactVerdict.UNCERTAIN
    return FactVerdict.CORRECT


def check_keypoint(keypoint: str, answer: str) -> FactScore:
    normalized_answer = _normalize(answer)
    compact_answer = _compact(answer)
    status = _status_only(keypoint)
    ids = _ID_PATTERN.findall(keypoint)
    dates = [
        f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        for year, month, day in _DATE_PATTERN.findall(keypoint)
    ]
    numbers = _numbers(keypoint)
    negated_numbers = _negated_boundary_numbers(keypoint)
    not_found_status = _not_found_status_match(keypoint, answer)

    if status is not None and not ids and not dates and not numbers:
        verdict = _status_verdict(keypoint, answer, status)
        return FactScore(
            keypoint=keypoint,
            verdict=verdict,
            reason=f"明确状态锚点：{status}",
        )

    verdicts: list[FactVerdict] = []
    if not_found_status:
        verdicts.append(FactVerdict.CORRECT)
    if ids:
        found = sum(1 for item in ids if _answer_has_id(normalized_answer, item))
        if found == len(ids):
            verdicts.append(FactVerdict.CORRECT)
        elif found == 0:
            verdicts.append(FactVerdict.MISSING)
        else:
            verdicts.append(FactVerdict.INCORRECT)

    if dates:
        answer_dates = {
            f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
            for year, month, day in _DATE_PATTERN.findall(answer)
        }
        date_found = all(item in answer_dates for item in dates if item)
        if date_found:
            verdicts.append(FactVerdict.CORRECT)
        elif not_found_status:
            verdicts.append(FactVerdict.UNCERTAIN)
        else:
            verdicts.append(FactVerdict.MISSING)

    if numbers:
        terms = set() if ids else _context_terms(keypoint)
        for expected, unit in numbers:
            if expected in negated_numbers:
                occurrences = _number_occurrences(answer, expected)
                if occurrences and not _answer_negates_number(answer, expected):
                    verdicts.append(FactVerdict.INCORRECT)
                else:
                    verdicts.append(FactVerdict.UNCERTAIN)
                continue
            verdicts.append(
                _number_verdict(
                    keypoint,
                    answer,
                    expected,
                    unit,
                    terms,
                    not_found_status=not_found_status,
                )
            )

    if not verdicts:
        candidate = _compact(keypoint)
        if len(candidate) >= 6 and candidate in compact_answer:
            return FactScore(
                keypoint=keypoint,
                verdict=FactVerdict.CORRECT,
                reason="完整短语在答案中逐字出现；仍需 Judge 处理否定和语义边界。",
            )
        return FactScore(
            keypoint=keypoint,
            verdict=FactVerdict.UNCERTAIN,
            reason="无自动可判定的事实锚点，需要 Judge 或人工复核。",
        )

    verdict = _combine_verdicts(verdicts)
    return FactScore(
        keypoint=keypoint,
        verdict=verdict,
        reason="基于 ID、日期、数量单位与邻近实体的确定性检查。",
    )


def score_facts(keypoints: list[str], answer: str) -> list[FactScore]:
    return [check_keypoint(keypoint, answer) for keypoint in keypoints if keypoint]
