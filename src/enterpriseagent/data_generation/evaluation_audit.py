"""候选评估集只读质量审查。

本模块只读取候选样本、正式文档与结构化业务数据，生成逐题审查建议；
不修改候选集，不改变审核状态，也不调用 Agent/RAG 生成标准答案。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from enterpriseagent.data_generation.business_data import DATA_VERSION
from enterpriseagent.data_generation.evaluation import section_answer, section_text
from enterpriseagent.data_generation.evaluation_validation import (
    EvaluationValidationReport,
    validate_evaluation_dataset,
)
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.company import CompanyConfig, DepartmentId, Role
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    EvaluationDataset,
    EvaluationSample,
    EvidenceItem,
    EvidenceSource,
    QuestionType,
)

GENERIC_SECTIONS = {"制度目的", "附则", "制度依据", "适用范围"}
GENERIC_TOPIC_TERMS = {
    "审批",
    "流程",
    "权限",
    "数据",
    "费用",
    "管理",
    "标准",
    "相关",
    "要求",
}
GENERIC_TERMS = {
    "公司",
    "企业",
    "员工",
    "制度",
    "规定",
    "要求",
    "管理",
    "流程",
    "相关",
    "主要",
    "方面",
    "需要",
    "遵守",
    "了解",
    "介绍",
    "哪些",
    "什么",
    "如何",
    "是否",
    "处理",
    "事项",
    "配合",
    "执行",
    "具体",
    "进一步",
    "说明",
    "能否",
    "那",
    "这",
    "该",
    "其",
    "并",
    "或",
    "等",
    "的",
    "与",
    "和",
    "及",
    "在",
    "对",
    "为",
    "了",
    "中",
    "星辰科技",
    "本制度",
}
PHASE3_EXPOSURE_PATTERNS = (
    "E0001",
    "E0002",
    "EXP-0344",
    "上海",
    "P1",
    "购房补贴",
)
ISSUE_LABELS = {
    "answer_error": "答案错误",
    "evidence_error": "证据错误",
    "insufficient_evidence": "证据不充分",
    "question_ambiguity": "问题歧义",
    "question_type_error": "题型错误",
    "difficulty_mismatch": "难度不匹配",
    "permission_error": "权限错误",
    "multi_turn_context_insufficient": "多轮上下文不足",
    "data_leak": "数据泄漏",
    "development_exposure_risk": "开发暴露风险",
}
SEVERITY_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1, "none": 0}


@dataclass(frozen=True)
class AuditIssue:
    code: str
    issue_type: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "issue_type": self.issue_type,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class SampleAudit:
    sample: EvaluationSample
    evidence_verification: list[dict[str, Any]] = field(default_factory=list)
    detected_issues: list[AuditIssue] = field(default_factory=list)
    suggested_question: str | None = None
    suggested_reference_answer: str | None = None
    suggested_evidence: list[dict[str, str]] = field(default_factory=list)
    suggested_question_type: str | None = None
    suggested_conversation: list[dict[str, str]] = field(default_factory=list)

    @property
    def severity(self) -> str:
        if not self.detected_issues:
            return "none"
        return max(
            (issue.severity for issue in self.detected_issues),
            key=lambda item: SEVERITY_ORDER[item],
        )

    @property
    def recommendation(self) -> str:
        if not self.detected_issues:
            return "ready_for_review"
        if any(issue.severity in {"critical", "high"} for issue in self.detected_issues):
            return "replace"
        if any(issue.severity == "medium" for issue in self.detected_issues):
            return "revise"
        return "manual_check"

    @property
    def needs_human_review(self) -> bool:
        return bool(self.detected_issues) or self.sample.question_type in {
            QuestionType.UNANSWERABLE,
            QuestionType.PERMISSION,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample.sample_id,
            "split": self.sample.split.value,
            "question_type": self.sample.question_type.value,
            "difficulty": self.sample.difficulty.value,
            "department": (
                self.sample.user_identity.department.value
                if self.sample.user_identity.department
                else None
            ),
            "question": self.sample.question,
            "original_reference_answer": self.sample.reference_answer,
            "original_evidence": [
                evidence.model_dump(mode="json") for evidence in self.sample.evidence
            ],
            "evidence_verification": self.evidence_verification,
            "detected_issues": [issue.to_dict() for issue in self.detected_issues],
            "severity": self.severity,
            "suggested_question": self.suggested_question,
            "suggested_reference_answer": self.suggested_reference_answer,
            "suggested_evidence": self.suggested_evidence,
            "suggested_question_type": self.suggested_question_type,
            "suggested_conversation": self.suggested_conversation,
            "review_recommendation": self.recommendation,
            "needs_human_review": self.needs_human_review,
        }


@dataclass
class AuditReport:
    dataset: EvaluationDataset
    source_sha256: str
    output_sha256: str
    validation: EvaluationValidationReport
    samples: list[SampleAudit]
    template_leaks: list[str]
    document_leaks: list[str]
    record_leaks: list[str]

    @property
    def unchanged(self) -> bool:
        return self.source_sha256 == self.output_sha256

    def summary(self) -> dict[str, Any]:
        issue_counts = Counter(
            issue.issue_type
            for sample in self.samples
            for issue in sample.detected_issues
        )
        severity_counts = Counter(sample.severity for sample in self.samples)
        recommendation_counts = Counter(
            sample.recommendation for sample in self.samples
        )
        type_counts = Counter(sample.sample.question_type.value for sample in self.samples)
        difficulty_counts = Counter(sample.sample.difficulty.value for sample in self.samples)
        split_counts = Counter(sample.sample.split.value for sample in self.samples)
        department_counts = Counter(
            (
                sample.sample.user_identity.department.value
                if sample.sample.user_identity.department
                else "unknown"
            )
            for sample in self.samples
        )
        group_counts = Counter(sample.sample.group_id for sample in self.samples)
        critical = [
            sample.sample.sample_id
            for sample in self.samples
            if sample.severity in {"critical", "high"}
        ]
        manual = [
            sample.sample.sample_id
            for sample in self.samples
            if sample.recommendation == "manual_check"
        ]
        return {
            "phase": "4.1.1",
            "source": {
                "path": "data/evaluation/evaluation_samples.json",
                "sha256_before": self.source_sha256,
                "sha256_after": self.output_sha256,
                "unchanged": self.unchanged,
            },
            "coverage": {
                "samples": len(self.samples),
                "audited": len(self.samples),
                "with_issues": sum(1 for sample in self.samples if sample.detected_issues),
                "without_issues": sum(
                    1 for sample in self.samples if not sample.detected_issues
                ),
            },
            "distributions": {
                "question_type": dict(sorted(type_counts.items())),
                "difficulty": dict(sorted(difficulty_counts.items())),
                "split": dict(sorted(split_counts.items())),
                "department": dict(sorted(department_counts.items())),
                "group": dict(sorted(group_counts.items())),
            },
            "validation": {
                "ok": self.validation.ok,
                "counts": self.validation.counts,
                "issues": [
                    {
                        "sample_id": issue.sample_id,
                        "code": issue.code,
                        "message": issue.message,
                    }
                    for issue in self.validation.issues
                ],
            },
            "issue_type_counts": dict(sorted(issue_counts.items())),
            "severity_counts": dict(sorted(severity_counts.items())),
            "review_recommendation_counts": dict(
                sorted(recommendation_counts.items())
            ),
            "critical_sample_ids": critical,
            "manual_review_sample_ids": manual,
            "template_leaks": self.template_leaks,
            "document_leaks": self.document_leaks,
            "record_leaks": self.record_leaks,
            "systemic_findings": self._systemic_findings(),
            "capability_limits": [
                "启发式词项与证据章节匹配只能标记待核查项，不能证明语义正确。",
                "参考答案由证据章节首句拼接生成，自动审核不替代人工事实确认。",
                "金额/日期/记录值只与原始证据做确定性对照，不验证未提供的隐含业务规则。",
                "多轮上下文依赖与跨文档必要性只能基于模板、结构和证据关系做启发式判断。",
                "文档 ACL 与业务工具 ACL 的运行状态不同，权限题需人工结合检索和工具路径确认。",
            ],
        }

    def _systemic_findings(self) -> list[str]:
        findings: list[str] = []
        type_topic = [
            sample
            for sample in self.samples
            if any(
                issue.code in {"topic_mismatch", "weak_topic_match"}
                for issue in sample.detected_issues
            )
        ]
        if type_topic:
            findings.append(
                f"{len(type_topic)} 道题的问题主题与证据主题弱匹配或明显不一致，"
                "集中在 single_document/cross_document/multi_turn 的模板化选题。"
            )
        generic = [
            sample
            for sample in self.samples
            if any(issue.code == "generic_section" for issue in sample.detected_issues)
        ]
        if generic:
            findings.append(
                f"{len(generic)} 道题使用了制度目的、制度依据、附则等抽象章节作为答案，"
                "导致答案空泛或不直接回答主题。"
            )
        multi_turn = [
            sample
            for sample in self.samples
            if any(
                issue.code == "multi_turn_dependency"
                for issue in sample.detected_issues
            )
        ]
        if multi_turn:
            findings.append(
                f"{len(multi_turn)} 道多轮题的最后一问重复完整主题，无法证明依赖前文。"
            )
        if self.template_leaks:
            findings.append(
                f"检测到 {len(self.template_leaks)} 类问题模板同时出现在 Dev/Test，"
                "存在模板泄漏风险，需按主题和证据重建划分。"
            )
        if self.document_leaks:
            findings.append(
                "文档级 Dev/Test 重叠：" + "、".join(self.document_leaks)
            )
        if self.record_leaks:
            findings.append(
                "结构化记录级 Dev/Test 重叠：" + "、".join(self.record_leaks)
            )
        return findings


# ---------------------------------------------------------------------------
# 基本文本与数据索引


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _terms(text: str) -> set[str]:
    raw = re.findall(r"[A-Za-z]+-\d+|[A-Za-z]{2,}|[\u4e00-\u9fff]+", text)
    splitter = re.compile(
        r"[\s，。；、：？！“”‘’（）()\[\]【】《》/\\|,.;:?!\"']+|"
        r"与|和|及|的|了|为|在|对|关于|方面|相关|主要|哪些|什么|如何|是否|"
        r"需要|遵守|了解|介绍|处理|事项|配合|执行|请|我想|作为|员工|公司|"
        r"具体|进一步|说明|能否|那|这|该|其|并|或|等"
    )
    terms: set[str] = set()
    for token in raw:
        if re.fullmatch(r"[A-Za-z]+-\d+|[A-Za-z]{2,}", token):
            terms.add(token.lower())
            continue
        for part in splitter.split(token):
            part = part.strip()
            if len(part) < 2:
                continue
            if part not in GENERIC_TERMS:
                terms.add(part)
            if len(part) > 2:
                for index in range(len(part) - 1):
                    bigram = part[index : index + 2]
                    if bigram not in GENERIC_TERMS:
                        terms.add(bigram)
    return terms


def _normalize_template(
    question: str,
    group_names: set[str],
    employee_names: set[str],
) -> str:
    text = question
    for name in sorted(group_names, key=len, reverse=True):
        if name:
            text = text.replace(name, "{topic}")
    for name in sorted(employee_names, key=len, reverse=True):
        if name:
            text = text.replace(name, "{name}")
    text = re.sub(r"\bE\d{4}\b", "{employee_id}", text)
    text = re.sub(r"\bEXP-\d{4}\b", "{expense_id}", text)
    text = re.sub(r"\bAPR-\d{4}\b", "{approval_id}", text)
    text = re.sub(r"\bL\d{4}\b", "{leave_id}", text)
    text = re.sub(r"\b20\d{2}\b", "{year}", text)
    text = re.sub(r"\d+(?:\.\d+)?", "{number}", text)
    return re.sub(r"\s+", "", text)


def _numeric_values(text: str) -> set[Decimal]:
    values: set[Decimal] = set()
    for token in re.findall(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])", text):
        try:
            values.add(Decimal(token))
        except InvalidOperation:
            continue
    return values


def _business_maps(dataset: BusinessDataset) -> dict[str, Any]:
    employees = {row.employee_id: row for row in dataset.employees}
    leave_balances = {row.employee_id: row for row in dataset.leave_balances}
    leave_records = {row.leave_id: row for row in dataset.leave_records}
    expenses = {row.expense_id: row for row in dataset.expense_claims}
    approvals = {row.approval_id: row for row in dataset.approvals}
    approval_by_expense = {row.expense_id: row for row in dataset.approvals}
    return {
        "employees": employees,
        "leave_balances": leave_balances,
        "leave_records": leave_records,
        "expenses": expenses,
        "approvals": approvals,
        "approval_by_expense": approval_by_expense,
    }


def _record_owner(
    source_id: str,
    location: str,
    maps: dict[str, Any],
) -> str | None:
    prefix = location.split("/", 1)[0]
    if prefix in {"employees", "leave_balances"}:
        return source_id
    if prefix == "leave_records":
        record = maps["leave_records"].get(source_id)
        return record.employee_id if record else None
    if prefix == "expense_claims":
        record = maps["expenses"].get(source_id)
        return record.employee_id if record else None
    if prefix == "approvals":
        record = maps["approvals"].get(source_id)
        if record is None:
            return None
        expense = maps["expenses"].get(record.expense_id)
        return expense.employee_id if expense else None
    return None


def _can_access(
    role: Role,
    user_id: str,
    department: DepartmentId | None,
    owner_id: str | None,
    maps: dict[str, Any],
) -> bool:
    if owner_id is None:
        return False
    if owner_id == user_id:
        return True
    owner = maps["employees"].get(owner_id)
    if owner is None or role != Role.MANAGER:
        return False
    return department is not None and owner.department == department


def _record_payload(
    source_id: str,
    location: str,
    maps: dict[str, Any],
) -> Any:
    prefix = location.split("/", 1)[0]
    if prefix == "employees":
        record = maps["employees"].get(source_id)
    elif prefix == "leave_balances":
        record = maps["leave_balances"].get(source_id)
    elif prefix == "leave_records":
        record = maps["leave_records"].get(source_id)
    elif prefix == "expense_claims":
        record = maps["expenses"].get(source_id)
    elif prefix == "approvals":
        record = maps["approvals"].get(source_id)
    else:
        record = None
    if record is None:
        return None
    return record.model_dump(mode="json")


def _document_section(
    documents: dict[str, EnterpriseDocument],
    document_id: str,
    section: str,
) -> str | None:
    document = documents.get(document_id)
    if document is None:
        return None
    if section == "allowed_roles":
        return None
    try:
        return section_text(document, section)
    except ValueError:
        return None


def _doc_header_terms(
    document: EnterpriseDocument,
    catalog_entry: Any,
) -> set[str]:
    text = " ".join(
        [
            document.metadata.title,
            getattr(catalog_entry, "topic", ""),
            " ".join(getattr(catalog_entry, "key_points", [])),
        ]
    )
    return _terms(text)


# ---------------------------------------------------------------------------
# 审查逻辑


def _issue(
    code: str,
    issue_type: str,
    severity: str,
    message: str,
) -> AuditIssue:
    return AuditIssue(code=code, issue_type=issue_type, severity=severity, message=message)


def _check_document_evidence(
    sample: EvaluationSample,
    evidence: Any,
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    question_terms: set[str],
) -> tuple[dict[str, Any], list[AuditIssue], bool]:
    entry = catalog.by_id.get(evidence.source_id)
    document = documents.get(evidence.source_id)
    issues: list[AuditIssue] = []
    section = None
    if section != "allowed_roles":
        section = _document_section(documents, evidence.source_id, evidence.location)
    header_terms: set[str] = set()
    section_terms: set[str] = set()
    if document is not None and entry is not None:
        header_terms = _doc_header_terms(document, entry)
        if section is not None:
            section_terms = _terms(section)
    header_overlap = sorted(question_terms & header_terms)
    section_overlap = sorted(question_terms & section_terms)
    header_strong = bool(header_overlap) and (
        len(header_overlap) >= 2
        or any(term not in GENERIC_TOPIC_TERMS for term in header_overlap)
    )
    strong_match = header_strong or len(section_overlap) >= 2
    verification: dict[str, Any] = {
        "source_type": evidence.source_type.value,
        "source_id": evidence.source_id,
        "location": evidence.location,
        "version": evidence.version,
        "document_exists": document is not None and entry is not None,
        "version_matches": bool(
            document is not None and evidence.version == document.metadata.version
        ),
        "section_exists": (
            True if evidence.location == "allowed_roles" else section is not None
        ),
        "allowed_roles": (
            [role.value for role in entry.allowed_roles] if entry is not None else []
        ),
        "question_header_overlap": header_overlap,
        "question_section_overlap": section_overlap,
        "strong_topic_match": strong_match,
        "generic_section": evidence.location in GENERIC_SECTIONS,
    }
    if document is None or entry is None:
        issues.append(
            _issue(
                "evidence_document_missing",
                ISSUE_LABELS["evidence_error"],
                "high",
                f"证据文档不存在：{evidence.source_id}",
            )
        )
    elif evidence.version != document.metadata.version:
        issues.append(
            _issue(
                "evidence_version_mismatch",
                ISSUE_LABELS["evidence_error"],
                "high",
                f"证据版本 {evidence.version} 与文档版本 {document.metadata.version} 不一致",
            )
        )
    if evidence.location != "allowed_roles" and (
        document is None or section is None
    ):
        issues.append(
            _issue(
                "evidence_section_missing",
                ISSUE_LABELS["evidence_error"],
                "high",
                f"证据章节不存在：{evidence.source_id}/{evidence.location}",
            )
        )
    return verification, issues, strong_match


def _check_structured_evidence(
    sample: EvaluationSample,
    evidence: Any,
    maps: dict[str, Any],
) -> tuple[dict[str, Any], list[AuditIssue], bool]:
    record = _record_payload(evidence.source_id, evidence.location, maps)
    owner = _record_owner(evidence.source_id, evidence.location, maps)
    accessible = _can_access(
        sample.user_identity.role,
        sample.user_identity.user_id,
        sample.user_identity.department,
        owner,
        maps,
    )
    issues: list[AuditIssue] = []
    verification = {
        "source_type": evidence.source_type.value,
        "source_id": evidence.source_id,
        "location": evidence.location,
        "version": evidence.version,
        "record_exists": record is not None,
        "version_matches": evidence.version == DATA_VERSION,
        "owner_id": owner,
        "accessible_by_sample_user": accessible,
        "record": record,
    }
    if record is None:
        issues.append(
            _issue(
                "evidence_record_missing",
                ISSUE_LABELS["evidence_error"],
                "high",
                f"业务记录不存在：{evidence.source_id}/{evidence.location}",
            )
        )
    if evidence.version != DATA_VERSION:
        issues.append(
            _issue(
                "evidence_data_version",
                ISSUE_LABELS["evidence_error"],
                "high",
                "证据业务数据版本与当前数据版本不一致",
            )
        )
    return verification, issues, accessible


def _answer_numeric_issues(
    sample: EvaluationSample,
    evidence_text: str,
) -> list[AuditIssue]:
    answer_values = {
        value
        for value in _numeric_values(sample.reference_answer)
        if not (Decimal(2000) <= value <= Decimal(2100))
    }
    evidence_values = {
        value
        for value in _numeric_values(evidence_text)
        if not (Decimal(2000) <= value <= Decimal(2100))
    }
    unsupported = sorted(answer_values - evidence_values)
    if not unsupported:
        return []
    return [
        _issue(
            "unsupported_numeric_fact",
            ISSUE_LABELS["answer_error"],
            "high",
            "参考答案包含证据中未出现的数值："
            + "、".join(str(value) for value in unsupported),
        )
    ]


def _best_document_evidence(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    *,
    count: int,
) -> list[Any]:
    question_terms = _terms(sample.question) | _terms(sample.group_name)
    candidates: list[tuple[float, str, str]] = []
    original_documents = {
        evidence.source_id
        for evidence in sample.evidence
        if evidence.source_type == EvidenceSource.DOCUMENT
    }
    for document_id, document in documents.items():
        entry = catalog.by_id.get(document_id)
        if entry is None or sample.user_identity.role not in entry.allowed_roles:
            continue
        if sample.question_type == QuestionType.CROSS_DOCUMENT:
            if document_id not in original_documents:
                continue
        elif (
            sample.user_identity.department is not None
            and entry.department != sample.user_identity.department
        ):
            continue
        header_terms = _doc_header_terms(document, entry)
        for section in entry.planned_sections:
            if section == "附则":
                continue
            try:
                text = section_text(document, section)
            except ValueError:
                continue
            section_terms = _terms(text)
            score = 2 * len(question_terms & header_terms) + len(
                question_terms & section_terms
            )
            if section in GENERIC_SECTIONS:
                score -= 1
            if score > 0:
                candidates.append((score, document_id, section))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected: list[tuple[str, str]] = []
    used_documents: set[str] = set()
    for _, document_id, section in candidates:
        if document_id in used_documents:
            continue
        selected.append((document_id, section))
        used_documents.add(document_id)
        if len(selected) >= count:
            break
    if not selected:
        return []
    return [
        EvidenceItem(
            source_type=EvidenceSource.DOCUMENT,
            source_id=document_id,
            location=section,
            version=documents[document_id].metadata.version,
        )
        for document_id, section in selected
    ]


def _make_suggestion(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
) -> tuple[str | None, str | None, list[dict[str, str]], str | None]:
    count = 2 if sample.question_type == QuestionType.CROSS_DOCUMENT else 1
    evidence_items = _best_document_evidence(
        sample, documents, catalog, count=count
    )
    if not evidence_items:
        evidence_items = [
            evidence
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.DOCUMENT
            and evidence.location != "allowed_roles"
        ]
    parts_question: list[str] = []
    parts_answer: list[str] = []
    legend: list[dict[str, str]] = []
    for evidence in evidence_items:
        document = documents.get(evidence.source_id)
        if document is None:
            continue
        try:
            section_text(document, evidence.location)
        except ValueError:
            continue
        parts_question.append(f"《{document.metadata.title}》中“{evidence.location}”")
        parts_answer.append(
            f"《{document.metadata.title}》："
            f"{section_answer(document, evidence.location)}"
        )
        legend.append(evidence.model_dump(mode="json"))
    if not parts_question:
        return None, None, [], None
    if len(parts_question) == 1:
        question = f"请说明{parts_question[0]}的主要内容。"
        qtype = QuestionType.SINGLE_DOCUMENT.value
    else:
        question = "请分别说明" + "；".join(parts_question) + "的主要内容。"
        qtype = QuestionType.CROSS_DOCUMENT.value
    return question, "\n".join(parts_answer), legend, qtype

def _check_permission(
    sample: EvaluationSample,
    maps: dict[str, Any],
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    document_acl = False
    business_target = False
    for evidence in sample.evidence:
        if evidence.source_type == EvidenceSource.DOCUMENT:
            entry = catalog.by_id.get(evidence.source_id)
            if entry is not None and sample.user_identity.role not in entry.allowed_roles:
                document_acl = True
        else:
            owner = _record_owner(evidence.source_id, evidence.location, maps)
            if owner is not None and owner != sample.user_identity.user_id:
                business_target = True
                if _can_access(
                    sample.user_identity.role,
                    sample.user_identity.user_id,
                    sample.user_identity.department,
                    owner,
                    maps,
                ):
                    issues.append(
                        _issue(
                            "permission_not_denied",
                            ISSUE_LABELS["permission_error"],
                            "high",
                            f"权限题目标记录实际可由当前用户访问：{evidence.source_id}",
                        )
                    )
    if document_acl and not business_target:
        issues.append(
            _issue(
                "permission_acl_status_ambiguous",
                ISSUE_LABELS["permission_error"],
                "medium",
                "文档 ACL 越权通常先被检索过滤为 insufficient_evidence，"
                "不能直接假定为业务工具 permission_denied；需人工确认预期状态。",
            )
        )
    if not document_acl and not business_target:
        issues.append(
            _issue(
                "permission_evidence_unclear",
                ISSUE_LABELS["permission_error"],
                "high",
                "未能从证据确认这是文档 ACL 还是业务记录权限拒绝场景。",
            )
        )
    for evidence in sample.evidence:
        if evidence.source_type == EvidenceSource.STRUCTURED_RECORD:
            record = _record_payload(evidence.source_id, evidence.location, maps)
            if record is not None:
                sensitive_keys = {
                    "total_days",
                    "used_days",
                    "remaining_days",
                    "amount_cny",
                    "approved_amount_cny",
                    "accommodation_cap_cny",
                }
                question_numbers = _numeric_values(sample.question)
                values = {
                    value
                    for key, value in record.items()
                    if key in sensitive_keys and isinstance(value, (int, float, str))
                }
                for value in values:
                    leaked = False
                    if isinstance(value, (int, float)):
                        leaked = Decimal(str(value)) in question_numbers
                    elif isinstance(value, str) and value:
                        leaked = value in sample.question
                    if leaked:
                        issues.append(
                            _issue(
                                "permission_question_leaks_record_value",
                                ISSUE_LABELS["data_leak"],
                                "high",
                                f"权限题问题中包含目标记录值 {value}，可能暴露受限数据。",
                            )
                        )
                        break
    return issues


def _unanswerable_corpus_check(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    maps: dict[str, Any],
) -> tuple[set[str], set[str]]:
    terms = _terms(sample.question)
    corpus = "\n".join(document.content for document in documents.values())
    corpus += "\n" + json.dumps(
        [
            record.model_dump(mode="json")
            for key in ("employees", "leave_balances", "expenses")
            for record in maps[key].values()
        ],
        ensure_ascii=False,
        default=str,
    )
    hits = {term for term in terms if term in corpus}
    return terms, hits


def _check_unanswerable(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    maps: dict[str, Any],
) -> list[AuditIssue]:
    terms, hits = _unanswerable_corpus_check(sample, documents, maps)
    if not terms:
        return []
    if len(hits) >= max(1, len(terms) // 2):
        return [
            _issue(
                "unanswerable_corpus_hit",
                ISSUE_LABELS["insufficient_evidence"],
                "medium",
                "无答案题的关键词在现有语料/业务数据中出现："
                + "、".join(sorted(hits)[:8])
                + "；需人工确认是否真的无答案。",
            )
        ]
    return []


def _check_multi_turn(sample: EvaluationSample) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    conversation = sample.conversation
    if len(conversation) < 2:
        issues.append(
            _issue(
                "multi_turn_structure",
                ISSUE_LABELS["multi_turn_context_insufficient"],
                "high",
                "多轮对话少于两轮。",
            )
        )
        return issues
    if conversation[-1].content.strip() != sample.question.strip():
        issues.append(
            _issue(
                "multi_turn_final_mismatch",
                ISSUE_LABELS["multi_turn_context_insufficient"],
                "medium",
                "question 与 conversation 最后一轮不一致。",
            )
        )
    group_terms = _terms(sample.group_name)
    final_terms = _terms(sample.question)
    if group_terms and group_terms & final_terms:
        issues.append(
            _issue(
                "multi_turn_dependency",
                ISSUE_LABELS["multi_turn_context_insufficient"],
                "medium",
                "最后一问重复完整主题，单独阅读也可回答，未充分体现多轮上下文依赖。",
            )
        )
    return issues


def _check_data_leaks(
    sample: EvaluationSample,
    template_by_split: dict[str, set[str]],
    doc_by_split: dict[str, set[str]],
    record_by_split: dict[str, set[str]],
    template: str,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if template in template_by_split["dev"] and template in template_by_split["test"]:
        issues.append(
            _issue(
                "template_leak",
                ISSUE_LABELS["data_leak"],
                "low",
                "问题模板同时出现在 Dev/Test，存在模板泄漏风险。",
            )
        )
    sample_docs = {
        evidence.source_id
        for evidence in sample.evidence
        if evidence.source_type == EvidenceSource.DOCUMENT
    }
    shared_docs = sorted(
        sample_docs & doc_by_split["dev"] & doc_by_split["test"]
    )
    if shared_docs:
        issues.append(
            _issue(
                "document_leak",
                ISSUE_LABELS["data_leak"],
                "medium",
                "证据文档同时出现在 Dev/Test：" + "、".join(shared_docs),
            )
        )
    sample_records = {
        evidence.source_id
        for evidence in sample.evidence
        if evidence.source_type == EvidenceSource.STRUCTURED_RECORD
    }
    shared_records = sorted(
        sample_records & record_by_split["dev"] & record_by_split["test"]
    )
    if shared_records:
        issues.append(
            _issue(
                "record_leak",
                ISSUE_LABELS["data_leak"],
                "high",
                "业务记录同时出现在 Dev/Test：" + "、".join(shared_records),
            )
        )
    return issues


def _check_reference_facts(
    sample: EvaluationSample,
    maps: dict[str, Any],
    evidence_text: str,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if sample.question_type == QuestionType.TOOL_CALL:
        record_evidence = [
            evidence
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.STRUCTURED_RECORD
        ]
        if not record_evidence:
            issues.append(
                _issue(
                    "tool_missing_record",
                    ISSUE_LABELS["insufficient_evidence"],
                    "high",
                    "工具题缺少结构化业务记录证据。",
                )
            )
        for evidence in record_evidence:
            record = _record_payload(evidence.source_id, evidence.location, maps)
            if record and evidence.location.startswith("leave_balances/"):
                for key in ("total_days", "used_days", "remaining_days"):
                    value = str(record.get(key))
                    if value not in sample.reference_answer:
                        issues.append(
                            _issue(
                                "tool_answer_fact",
                                ISSUE_LABELS["answer_error"],
                                "high",
                                f"工具题参考答案缺少/错配 {key}={value}。",
                            )
                        )
    if sample.question_type == QuestionType.MULTI_HOP:
        if len(sample.evidence) < 2:
            issues.append(
                _issue(
                    "multi_hop_single_evidence",
                    ISSUE_LABELS["question_type_error"],
                    "high",
                    "多跳题证据少于两个来源，未体现多跳依赖。",
                )
            )
        if not any(
            evidence.source_type == EvidenceSource.STRUCTURED_RECORD
            for evidence in sample.evidence
        ):
            issues.append(
                _issue(
                    "multi_hop_missing_structured",
                    ISSUE_LABELS["question_type_error"],
                    "high",
                    "多跳题未使用结构化业务记录。",
                )
            )
        for evidence in sample.evidence:
            if evidence.source_type == EvidenceSource.STRUCTURED_RECORD:
                record = _record_payload(evidence.source_id, evidence.location, maps)
                if record is None:
                    continue
                keys: tuple[str, ...] = ()
                if evidence.location.startswith("expense_claims/"):
                    keys = ("amount_cny", "status")
                elif evidence.location.startswith("leave_balances/"):
                    keys = ("total_days", "used_days", "remaining_days")
                elif evidence.location.startswith("employees/"):
                    keys = ("role",)
                for key in keys:
                    if key in record and str(record[key]) not in sample.reference_answer:
                        issues.append(
                            _issue(
                                "multi_hop_answer_fact",
                                ISSUE_LABELS["answer_error"],
                                "medium",
                                f"多跳题参考答案未包含证据字段 {key}={record[key]}。",
                            )
                        )
    return issues


def audit_evaluation_dataset(
    dataset: EvaluationDataset,
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
    company: CompanyConfig,
    *,
    source_sha256: str = "",
    output_sha256: str = "",
) -> AuditReport:
    validation = validate_evaluation_dataset(dataset, catalog, documents, business)
    maps = _business_maps(business)
    group_names = {sample.group_name for sample in dataset.samples}
    employee_names = {employee.full_name for employee in business.employees}
    template_by_split: dict[str, set[str]] = {"dev": set(), "test": set()}
    doc_by_split: dict[str, set[str]] = {"dev": set(), "test": set()}
    record_by_split: dict[str, set[str]] = {"dev": set(), "test": set()}
    templates: dict[str, str] = {}
    for sample in dataset.samples:
        template = _normalize_template(sample.question, group_names, employee_names)
        templates[sample.sample_id] = template
        template_by_split[sample.split.value].add(template)
        for evidence in sample.evidence:
            if evidence.source_type == EvidenceSource.DOCUMENT:
                doc_by_split[sample.split.value].add(evidence.source_id)
            else:
                record_by_split[sample.split.value].add(evidence.source_id)

    audits: list[SampleAudit] = []
    for sample in dataset.samples:
        issues: list[AuditIssue] = []
        question_terms = _terms(sample.question) | _terms(sample.group_name)
        if sample.question_type == QuestionType.MULTI_TURN:
            for turn in sample.conversation:
                question_terms |= _terms(turn.content)
        evidence_verifications: list[dict[str, Any]] = []
        evidence_text_parts: list[str] = []
        strong_matches = 0
        document_evidence_count = 0
        generic_count = 0
        doc_evidence_items = [
            evidence
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.DOCUMENT
        ]
        for evidence in sample.evidence:
            if evidence.source_type == EvidenceSource.DOCUMENT:
                verification, evidence_issues, strong = _check_document_evidence(
                    sample,
                    evidence,
                    catalog,
                    documents,
                    question_terms,
                )
                evidence_verifications.append(verification)
                issues.extend(evidence_issues)
                document_evidence_count += 1
                if strong:
                    strong_matches += 1
                section = _document_section(
                    documents, evidence.source_id, evidence.location
                )
                if section:
                    evidence_text_parts.append(section)
                if verification.get("generic_section"):
                    generic_count += 1
            else:
                verification, evidence_issues, accessible = _check_structured_evidence(
                    sample, evidence, maps
                )
                evidence_verifications.append(verification)
                issues.extend(evidence_issues)
                record = verification.get("record")
                if record is not None:
                    evidence_text_parts.append(
                        json.dumps(record, ensure_ascii=False, default=str)
                    )
                if sample.answerable and not accessible:
                    issues.append(
                        _issue(
                            "evidence_record_permission",
                            ISSUE_LABELS["permission_error"],
                            "high",
                            f"可回答样本引用了当前用户无权访问的业务记录：{evidence.source_id}",
                        )
                    )
        evidence_text = "\n".join(evidence_text_parts)
        if (
            document_evidence_count
            and sample.question_type != QuestionType.PERMISSION
            and strong_matches == 0
        ):
            issues.append(
                _issue(
                    "topic_mismatch",
                    ISSUE_LABELS["answer_error"],
                    "high",
                    "问题主题与证据文档/章节主题没有足够重叠，答案很可能未回答问题。",
                )
            )
        elif (
            document_evidence_count > 1
            and sample.question_type != QuestionType.PERMISSION
            and strong_matches < document_evidence_count
        ):
            issues.append(
                _issue(
                    "weak_topic_match",
                    ISSUE_LABELS["insufficient_evidence"],
                    "medium",
                    "跨文档题中至少一个证据章节与问题主题弱匹配。",
                )
            )
        if generic_count and sample.question_type in {
            QuestionType.SINGLE_DOCUMENT,
            QuestionType.CROSS_DOCUMENT,
            QuestionType.MULTI_TURN,
        }:
            issues.append(
                _issue(
                    "generic_section",
                    ISSUE_LABELS["insufficient_evidence"],
                    "medium",
                    "参考答案使用了制度目的/制度依据/附则等抽象章节，可能空泛或不直接回答。",
                )
            )
        if (
            sample.question_type == QuestionType.CROSS_DOCUMENT
            and len(doc_evidence_items) >= 2
            and any(
                marker in sample.question
                for marker in ("相关制度", "配合", "衔接", "同时遵守")
            )
        ):
            related = False
            for first in doc_evidence_items:
                first_entry = catalog.by_id.get(first.source_id)
                for second in doc_evidence_items:
                    if first.source_id == second.source_id:
                        continue
                    second_entry = catalog.by_id.get(second.source_id)
                    if first_entry and second_entry and (
                        second.source_id in first_entry.related_documents
                        or first.source_id in second_entry.related_documents
                    ):
                        related = True
            if not related:
                issues.append(
                    _issue(
                        "cross_relation_unverified",
                        ISSUE_LABELS["insufficient_evidence"],
                        "medium",
                        "两份证据文档未在目录 related_documents 中建立关系，"
                        "“相关制度配合执行”需要人工确认。",
                    )
                )
        if sample.question_type == QuestionType.MULTI_TURN:
            issues.extend(_check_multi_turn(sample))
        if sample.question_type == QuestionType.PERMISSION:
            issues.extend(_check_permission(sample, maps, documents, catalog))
        if sample.question_type == QuestionType.UNANSWERABLE:
            terms, hits = _unanswerable_corpus_check(sample, documents, maps)
            evidence_verifications.append(
                {
                    "source_type": "corpus",
                    "source_id": "authorized_corpus",
                    "location": "documents_and_structured_data",
                    "version": DATA_VERSION,
                    "question_key_terms": sorted(terms),
                    "corpus_key_term_hits": sorted(hits),
                    "exact_answer_confirmed": False,
                }
            )
            issues.extend(_check_unanswerable(sample, documents, maps))
        issues.extend(_check_reference_facts(sample, maps, evidence_text))
        issues.extend(_answer_numeric_issues(sample, evidence_text))
        if sample.question_type == QuestionType.UNANSWERABLE:
            issues.append(
                _issue(
                    "unanswerable_manual_confirmation",
                    ISSUE_LABELS["insufficient_evidence"],
                    "low",
                    "无答案题无法由自动规则证明语料必然缺失，需人工确认无答案边界。",
                )
            )
        issues.extend(
            _check_data_leaks(
                sample,
                template_by_split,
                doc_by_split,
                record_by_split,
                templates[sample.sample_id],
            )
        )
        if any(
            pattern in sample.question
            or any(
                pattern in evidence.source_id
                for evidence in sample.evidence
            )
            for pattern in PHASE3_EXPOSURE_PATTERNS
        ):
            issues.append(
                _issue(
                    "phase3_exposure",
                    ISSUE_LABELS["development_exposure_risk"],
                    "low",
                    "样本与 Phase 3 手动验收/回归涉及的员工、报销或主题存在重叠。",
                )
            )
        # Validation issues are retained in verification; high-value ones are
        # promoted into per-sample detected issues as well.
        for validation_issue in validation.issues:
            if validation_issue.sample_id != sample.sample_id:
                continue
            severity = (
                "high"
                if validation_issue.code.startswith("permission.")
                or validation_issue.code.startswith("split.")
                else "medium"
            )
            issue_type = (
                ISSUE_LABELS["permission_error"]
                if validation_issue.code.startswith("permission.")
                else ISSUE_LABELS["data_leak"]
                if validation_issue.code.startswith("split.")
                else ISSUE_LABELS["evidence_error"]
            )
            issues.append(
                _issue(
                    "validator_" + validation_issue.code,
                    issue_type,
                    severity,
                    validation_issue.message,
                )
            )

        suggested_question = suggested_answer = suggested_type = None
        suggested_evidence: list[dict[str, str]] = []
        suggested_conversation: list[dict[str, str]] = []
        if issues and any(
            issue.code in {"topic_mismatch", "weak_topic_match", "generic_section"}
            for issue in issues
        ):
            suggested_question, suggested_answer, suggested_evidence, suggested_type = (
                _make_suggestion(sample, documents, catalog)
            )
        if (
            sample.question_type == QuestionType.PERMISSION
            and any(
                issue.code == "permission_question_leaks_record_value"
                for issue in issues
            )
        ):
            employee_match = re.search(r"E\d{4}", sample.question)
            if employee_match:
                suggested_question = (
                    f"帮我查一下员工 {employee_match.group(0)} 的 2026 年年假余额。"
                    if "年假" in sample.question
                    else sample.question
                )
                suggested_answer = sample.reference_answer
                suggested_evidence = [
                    evidence.model_dump(mode="json")
                    for evidence in sample.evidence
                ]
                suggested_type = QuestionType.PERMISSION.value
        if sample.question_type == QuestionType.MULTI_TURN:
            best_question, best_answer, best_evidence, _ = _make_suggestion(
                sample, documents, catalog
            )
            suggested_question = "那具体有哪些要求？"
            suggested_answer = best_answer or sample.reference_answer
            suggested_evidence = best_evidence or [
                evidence.model_dump(mode="json") for evidence in sample.evidence
            ]
            suggested_type = QuestionType.MULTI_TURN.value
            _ = best_question
            suggested_conversation = [
                {"role": "user", "content": f"我想了解公司关于{sample.group_name}方面的规定。"},
                {"role": "assistant", "content": "可以，请说明你关心的具体问题。"},
                {"role": "user", "content": "那具体有哪些要求？"},
            ]
        audits.append(
            SampleAudit(
                sample=sample,
                evidence_verification=evidence_verifications,
                detected_issues=issues,
                suggested_question=suggested_question,
                suggested_reference_answer=suggested_answer,
                suggested_evidence=suggested_evidence,
                suggested_question_type=suggested_type,
                suggested_conversation=suggested_conversation,
            )
        )

    all_docs = doc_by_split["dev"] & doc_by_split["test"]
    all_records = record_by_split["dev"] & record_by_split["test"]
    all_templates = template_by_split["dev"] & template_by_split["test"]
    return AuditReport(
        dataset=dataset,
        source_sha256=source_sha256,
        output_sha256=output_sha256,
        validation=validation,
        samples=audits,
        template_leaks=sorted(all_templates),
        document_leaks=sorted(all_docs),
        record_leaks=sorted(all_records),
    )


def write_audit_outputs(report: AuditReport, output_dir: Path) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "audit_results.jsonl"
    summary_path = output / "audit_summary.json"
    report_path = output / "audit_report.md"
    with results_path.open("w", encoding="utf-8") as file:
        for sample in report.samples:
            file.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    summary = report.summary()
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(_render_markdown(report, summary), encoding="utf-8")
    return {
        "results": results_path,
        "summary": summary_path,
        "report": report_path,
    }


def _render_markdown(report: AuditReport, summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 4.1.1 候选评估集质量审查报告",
        "",
        "本报告为只读审查结果，不代表人工审核通过，也未修改原始候选集。",
        "",
        "## 覆盖与哈希",
        "",
        f"- 样本数：{summary['coverage']['audited']}",
        f"- 原始评估集 SHA256：`{summary['source']['sha256_before']}`",
        f"- 审查后 SHA256：`{summary['source']['sha256_after']}`",
        f"- 原始文件未变化：{summary['source']['unchanged']}",
        "",
        "## 分布",
        "",
        "| 维度 | 分布 |",
        "| --- | --- |",
    ]
    for name, values in summary["distributions"].items():
        lines.append(
            f"| {name} | "
            + "、".join(f"{key}:{value}" for key, value in values.items())
            + " |"
        )
    lines.extend(
        [
            "",
            "## 审查建议",
            "",
            "| 建议 | 数量 |",
            "| --- | --- |",
        ]
    )
    for key, value in summary["review_recommendation_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "> 一道题可以包含多个缺陷，下表按缺陷实例计数，不等于样本数。",
            "",
            "## 缺陷类型",
            "",
            "| 类型 | 数量 |",
            "| --- | --- |",
        ]
    )
    for key, value in summary["issue_type_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## 系统性问题",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["systemic_findings"])
    lines.extend(
        [
            "",
            "## 高严重度样本",
            "",
            "| sample_id | 严重度 | 建议 | 问题 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for sample in report.samples:
        if sample.severity not in {"critical", "high"}:
            continue
        codes = "、".join(issue.code for issue in sample.detected_issues)
        lines.append(
            f"| {sample.sample.sample_id} | {sample.severity} | "
            f"{sample.recommendation} | {codes} |"
        )
    lines.extend(
        [
            "",
            "## 需人工重点确认",
            "",
            "- 高严重度/建议替换："
            + ("、".join(summary["critical_sample_ids"]) or "无"),
            "- 建议人工核查："
            + ("、".join(summary["manual_review_sample_ids"]) or "无"),
            "- 建议保留待人工确认："
            + (
                "、".join(
                    sample.sample.sample_id
                    for sample in report.samples
                    if sample.recommendation == "ready_for_review"
                )
                or "无"
            ),
            "",
            "## 逐题覆盖",
            "",
            "| sample_id | split | type | difficulty | severity | recommendation | issues |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for sample in report.samples:
        codes = "、".join(issue.code for issue in sample.detected_issues) or "-"
        lines.append(
            f"| {sample.sample.sample_id} | {sample.sample.split.value} | "
            f"{sample.sample.question_type.value} | {sample.sample.difficulty.value} | "
            f"{sample.severity} | {sample.recommendation} | {codes} |"
        )
    lines.extend(
        [
            "",
            "## 自动审查限制",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["capability_limits"])
    lines.append("")
    return "\n".join(lines)
