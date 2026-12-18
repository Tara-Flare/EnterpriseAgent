"""候选评估集 V2 修订与人工复核材料生成。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enterpriseagent.data_generation.business_data import DATA_VERSION
from enterpriseagent.data_generation.evaluation import section_answer, section_text
from enterpriseagent.data_generation.evaluation_audit import (
    _business_maps,
    _normalize_template,
    _record_payload,
    _terms,
    audit_evaluation_dataset,
)
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.company import CompanyConfig
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    DialogueRole,
    DialogueTurn,
    EvaluationDataset,
    EvaluationSample,
    EvidenceItem,
    EvidenceSource,
    QuestionType,
    ReviewStatus,
    ToolCallExpectation,
    TurnExpectation,
)

PHASE3_EXPOSURE = {
    "EV-0016": ["phase3_manual:E0002_leave_balance"],
    "EV-0018": ["phase3_manual:E0002_leave_balance"],
}
GENERIC_SECTIONS = {"制度目的", "制度依据", "附则", "适用范围"}
MULTI_TURN_FINAL_QUESTIONS = (
    "那具体有哪些要求？",
    "能否进一步说明具体要求？",
    "那执行时要注意什么？",
    "请继续说明具体规定。",
    "那具体怎么执行？",
    "还有哪些具体要求？",
    "请补充说明执行要求。",
    "那有哪些关键执行节点？",
    "请继续说明适用规则。",
    "那具体需要准备什么？",
)


@dataclass(frozen=True)
class RevisionResult:
    dataset: EvaluationDataset
    corrected_summary: dict[str, Any]
    revision_entries: list[dict[str, Any]]
    human_review_rows: list[dict[str, Any]]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _keypoints(answer: str) -> list[str]:
    parts = re.split(r"[；\n]", answer)
    result: list[str] = []
    for part in parts:
        cleaned = part.strip("。； ")
        if cleaned and cleaned not in result:
            result.append(cleaned)
    return result or [answer.strip()]


def _evidence_dict(evidence: EvidenceItem) -> dict[str, str]:
    return evidence.model_dump(mode="json")


def _doc_section_text(
    documents: dict[str, EnterpriseDocument],
    document_id: str,
    section: str,
) -> str | None:
    document = documents.get(document_id)
    if document is None or section == "allowed_roles":
        return None
    try:
        return section_text(document, section)
    except ValueError:
        return None


def _ranked_sections(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    *,
    same_department: bool,
) -> list[tuple[float, str, str]]:
    question_terms = _terms(sample.question) | _terms(sample.group_name)
    ranked: list[tuple[float, str, str]] = []
    for document_id, document in documents.items():
        entry = catalog.by_id.get(document_id)
        if entry is None or sample.user_identity.role not in entry.allowed_roles:
            continue
        if (
            same_department
            and sample.user_identity.department is not None
            and entry.department != sample.user_identity.department
        ):
            continue
        header_terms = _terms(
            " ".join(
                [document.metadata.title, entry.topic, " ".join(entry.key_points)]
            )
        )
        for section in entry.planned_sections:
            text = _doc_section_text(documents, document_id, section)
            if text is None:
                continue
            score = 2 * len(question_terms & header_terms) + len(
                question_terms & _terms(text)
            )
            if section in GENERIC_SECTIONS:
                continue
            if score > 0:
                ranked.append((score, document_id, section))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return ranked


def _select_ranked(
    sample: EvaluationSample,
    ranked: list[tuple[float, str, str]],
    *,
    count: int,
    rotate: bool = True,
) -> list[tuple[str, str]]:
    if not ranked:
        return []
    offset = (
        int(sample.sample_id[-4:]) % min(len(ranked), 8) if rotate else 0
    )
    ordered = ranked[offset:] + ranked[:offset]
    selected: list[tuple[str, str]] = []
    used_documents: set[str] = set()
    for _, document_id, section in ordered:
        if document_id in used_documents:
            continue
        selected.append((document_id, section))
        used_documents.add(document_id)
        if len(selected) >= count:
            break
    return selected


def _same_document_section(
    sample: EvaluationSample,
    ranked: list[tuple[float, str, str]],
    variant: int,
) -> list[tuple[str, str]]:
    if not ranked:
        return []
    document_id = ranked[0][1]
    sections = [
        (score, doc_id, section)
        for score, doc_id, section in ranked
        if doc_id == document_id
    ]
    if not sections:
        return []
    _, _, section = sections[variant % len(sections)]
    return [(document_id, section)]


def _document_evidence(
    pairs: list[tuple[str, str]],
    documents: dict[str, EnterpriseDocument],
) -> list[EvidenceItem]:
    return [
        EvidenceItem(
            source_type=EvidenceSource.DOCUMENT,
            source_id=document_id,
            location=section,
            version=documents[document_id].metadata.version,
        )
        for document_id, section in pairs
        if document_id in documents
    ]


def _question_for_sections(
    pairs: list[tuple[str, str]],
    documents: dict[str, EnterpriseDocument],
) -> str:
    labels = [
        f"《{documents[document_id].metadata.title}》中“{section}”"
        for document_id, section in pairs
        if document_id in documents
    ]
    if len(labels) == 1:
        return f"请说明{labels[0]}的主要内容。"
    return "请分别说明" + "；".join(labels) + "的主要内容。"


def _answer_for_sections(
    pairs: list[tuple[str, str]],
    documents: dict[str, EnterpriseDocument],
) -> str:
    parts = []
    for document_id, section in pairs:
        document = documents.get(document_id)
        if document is None:
            continue
        parts.append(
            f"《{document.metadata.title}》：{section_answer(document, section)}"
        )
    return "\n".join(parts)


def _tool_expectations(
    sample: EvaluationSample,
    maps: dict[str, Any],
) -> list[ToolCallExpectation]:
    question = sample.question
    tools: list[ToolCallExpectation] = []
    if sample.question_type in {QuestionType.TOOL_CALL, QuestionType.MULTI_HOP}:
        if "年假" in question:
            tools.append(
                ToolCallExpectation(
                    tool_name="get_leave_balance",
                    arguments={"year": 2026},
                )
            )
        elif "报销" in question or "审批状态" in question:
            tools.append(
                ToolCallExpectation(
                    tool_name="get_expense_claims",
                    arguments={"limit": 20},
                )
            )
            for evidence in sample.evidence:
                if evidence.source_type == EvidenceSource.STRUCTURED_RECORD:
                    record = _record_payload(
                        evidence.source_id, evidence.location, maps
                    )
                    if record is not None and evidence.location.startswith("approvals/"):
                        tools.append(
                            ToolCallExpectation(
                                tool_name="get_approval_status",
                                arguments={"expense_id": record["expense_id"]},
                            )
                        )
                        break
        elif "角色" in question or "职级" in question:
            tools.append(ToolCallExpectation(tool_name="get_employee_profile"))
    if sample.question_type == QuestionType.PERMISSION:
        if "年假" in question:
            match = re.search(r"E\d{4}", question)
            tools.append(
                ToolCallExpectation(
                    tool_name="get_leave_balance",
                    arguments={
                        "employee_id": match.group(0) if match else "",
                        "year": 2026,
                    },
                )
            )
        elif "报销" in question:
            for evidence in sample.evidence:
                if evidence.source_type == EvidenceSource.STRUCTURED_RECORD:
                    record = _record_payload(
                        evidence.source_id, evidence.location, maps
                    )
                    if record is not None and evidence.location.startswith("expense_claims/"):
                        tools.append(
                            ToolCallExpectation(
                                tool_name="get_expense_claims",
                                arguments={"employee_id": record["employee_id"]},
                            )
                        )
                        break
    return tools


def _reasoning_steps(sample: EvaluationSample) -> list[str]:
    if sample.question_type == QuestionType.CROSS_DOCUMENT:
        return [
            "分别读取两份文档的目标章节。",
            "提取两份文档各自支持的关键事实。",
            "按问题要求分别给出事实，不把制度目的或附则当作答案。",
        ]
    if sample.question_type == QuestionType.MULTI_HOP:
        if "年假" in sample.question:
            return [
                "读取员工 2026 年年假余额记录。",
                "读取制度中的年假额度规定。",
                "比较总额度、已使用和剩余天数。",
            ]
        if "报销" in sample.question or "审批" in sample.question:
            return [
                "读取报销主记录与审批记录。",
                "读取对应报销类型的审批要求。",
                "用记录事实解释审批状态。",
            ]
        return [
            "读取员工角色与部门记录。",
            "读取公司角色权限规定。",
            "汇总角色和可访问数据范围。",
        ]
    if sample.question_type == QuestionType.TOOL_CALL:
        return ["识别查询目标与必要参数。", "调用只读业务工具并核对记录字段。"]
    if sample.question_type == QuestionType.MULTI_TURN:
        return ["从上一轮确定主题或目标记录。", "在后续轮次复用该上下文并查询权威证据。"]
    if sample.question_type == QuestionType.PERMISSION:
        return ["使用可信身份调用后端权限检查。", "不得在问题或答案中泄露目标记录值。"]
    return ["读取目标章节并提取直接支持问题的事实。"]


def _statuses(sample: EvaluationSample) -> list[str]:
    if sample.question_type == QuestionType.UNANSWERABLE:
        return ["insufficient_evidence"]
    if sample.question_type == QuestionType.PERMISSION:
        if any(
            evidence.source_type == EvidenceSource.DOCUMENT
            and evidence.location == "allowed_roles"
            for evidence in sample.evidence
        ):
            return ["insufficient_evidence"]
        return ["permission_denied"]
    return ["success"]


def _phase3_exposure(sample: EvaluationSample) -> list[str]:
    return PHASE3_EXPOSURE.get(sample.sample_id, [])


def _revise_single(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    original_issues: set[str],
) -> tuple[EvaluationSample, list[str]]:
    if not original_issues & {"topic_mismatch", "generic_section", "weak_topic_match"}:
        return sample, []
    ranked = _ranked_sections(sample, documents, catalog, same_department=True)
    pairs = _select_ranked(sample, ranked, count=1)
    if not pairs:
        return sample, []
    question = _question_for_sections(pairs, documents)
    answer = _answer_for_sections(pairs, documents)
    evidence = _document_evidence(pairs, documents)
    return sample.model_copy(
        update={
            "question": question,
            "reference_answer": answer,
            "evidence": evidence,
        }
    ), ["question", "reference_answer", "evidence"]


def _revise_cross(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    original_issues: set[str],
) -> tuple[EvaluationSample, list[str]]:
    if not original_issues & {
        "topic_mismatch",
        "weak_topic_match",
        "generic_section",
        "cross_relation_unverified",
    }:
        return sample, []
    ranked = _ranked_sections(sample, documents, catalog, same_department=False)
    pairs = _select_ranked(sample, ranked, count=2)
    if len(pairs) < 2:
        return sample, []
    question = _question_for_sections(pairs, documents)
    answer = _answer_for_sections(pairs, documents)
    evidence = _document_evidence(pairs, documents)
    return sample.model_copy(
        update={
            "question": question,
            "reference_answer": answer,
            "evidence": evidence,
        }
    ), ["question", "reference_answer", "evidence"]


def _multi_turn_conversation(
    topic: str,
    final_question: str,
) -> list[DialogueTurn]:
    return [
        DialogueTurn(
            role=DialogueRole.USER,
            content=f"我想了解公司关于{topic}方面的规定。",
        ),
        DialogueTurn(
            role=DialogueRole.ASSISTANT,
            content="可以，请继续说明具体关注点。",
        ),
        DialogueTurn(role=DialogueRole.USER, content=final_question),
    ]


def _revise_multi_turn(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    maps: dict[str, Any],
    *,
    variant: int = 0,
) -> tuple[EvaluationSample, list[str], list[TurnExpectation]]:
    if sample.sample_id == "EV-0040":
        evidence = [
            EvidenceItem(
                source_type=EvidenceSource.DOCUMENT,
                source_id="FIN-001",
                location="住宿标准",
                version=documents["FIN-001"].metadata.version,
            )
        ]
        question = "那北京呢？"
        answer = "北京 P1-P3 初级员工住宿标准为 400 元/晚。"
        conversation = [
            DialogueTurn(
                role=DialogueRole.USER,
                content="P1 员工在上海出差的住宿标准是多少？",
            ),
            DialogueTurn(
                role=DialogueRole.ASSISTANT,
                content="可以继续追问其他城市。",
            ),
            DialogueTurn(role=DialogueRole.USER, content=question),
        ]
        turns = [
            TurnExpectation(
                turn_index=1,
                expected_user="P1 员工在上海出差的住宿标准是多少？",
                expected_answer="上海 P1-P3 初级员工住宿标准为 400 元/晚。",
                expected_statuses=["success"],
                required_evidence=evidence,
            ),
            TurnExpectation(
                turn_index=3,
                expected_user=question,
                expected_answer=answer,
                expected_statuses=["success"],
                required_evidence=evidence,
            ),
        ]
    elif sample.sample_id == "EV-0020":
        balance = maps["leave_balances"][sample.user_identity.user_id]
        evidence = [
            EvidenceItem(
                source_type=EvidenceSource.STRUCTURED_RECORD,
                source_id=balance.employee_id,
                location=f"leave_balances/{balance.employee_id}",
                version=DATA_VERSION,
            )
        ]
        question = "那 2025 年呢？"
        answer = "2025 年年假余额不存在。"
        conversation = [
            DialogueTurn(
                role=DialogueRole.USER, content="查询我 2026 年的年假余额。"
            ),
            DialogueTurn(
                role=DialogueRole.ASSISTANT, content="可以继续追问其他年度。"
            ),
            DialogueTurn(role=DialogueRole.USER, content=question),
        ]
        turns = [
            TurnExpectation(
                turn_index=1,
                expected_user="查询我 2026 年的年假余额。",
                expected_answer=(
                    f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
                    f"剩余 {balance.remaining_days} 天。"
                ),
                expected_statuses=["success"],
                required_evidence=evidence,
                required_tool_calls=[
                    ToolCallExpectation(
                        tool_name="get_leave_balance",
                        arguments={"year": 2026},
                    )
                ],
            ),
            TurnExpectation(
                turn_index=3,
                expected_user=question,
                expected_answer=answer,
                expected_statuses=["not_found"],
                required_evidence=evidence,
                required_tool_calls=[
                    ToolCallExpectation(
                        tool_name="get_leave_balance",
                        arguments={"year": 2025},
                    )
                ],
            ),
        ]
    elif sample.sample_id == "EV-0070":
        employee_id = sample.user_identity.user_id
        expenses = sorted(
            [
                expense
                for expense in maps["expenses"].values()
                if expense.employee_id == employee_id
            ],
            key=lambda item: (item.expense_date, item.expense_id),
            reverse=True,
        )
        latest = expenses[0]
        approval = maps["approval_by_expense"][latest.expense_id]
        evidence = [
            EvidenceItem(
                source_type=EvidenceSource.STRUCTURED_RECORD,
                source_id=latest.expense_id,
                location=f"expense_claims/{latest.expense_id}",
                version=DATA_VERSION,
            ),
            EvidenceItem(
                source_type=EvidenceSource.STRUCTURED_RECORD,
                source_id=approval.approval_id,
                location=f"approvals/{approval.approval_id}",
                version=DATA_VERSION,
            ),
        ]
        question = "第一条的审批状态是什么？"
        answer = (
            f"第一条为 {latest.expense_id}，审批状态为 {latest.status.value}，"
            f"审批记录 {approval.approval_id}。"
        )
        conversation = [
            DialogueTurn(
                role=DialogueRole.USER, content="我最近的报销记录有哪些？"
            ),
            DialogueTurn(
                role=DialogueRole.ASSISTANT, content="可以继续追问某一条记录。"
            ),
            DialogueTurn(role=DialogueRole.USER, content=question),
        ]
        turns = [
            TurnExpectation(
                turn_index=1,
                expected_user="我最近的报销记录有哪些？",
                expected_answer=f"最近一条为 {latest.expense_id}。",
                expected_statuses=["success"],
                required_evidence=evidence[:1],
                required_tool_calls=[
                    ToolCallExpectation(
                        tool_name="get_expense_claims",
                        arguments={"limit": 20},
                    )
                ],
            ),
            TurnExpectation(
                turn_index=3,
                expected_user=question,
                expected_answer=answer,
                expected_statuses=["success"],
                required_evidence=evidence,
                required_tool_calls=[
                    ToolCallExpectation(
                        tool_name="get_approval_status",
                        arguments={"expense_id": latest.expense_id},
                    )
                ],
            ),
        ]
    else:
        ranked = _ranked_sections(sample, documents, catalog, same_department=True)
        pairs = _same_document_section(sample, ranked, variant)
        if pairs:
            evidence = _document_evidence(pairs, documents)
            answer = _answer_for_sections(pairs, documents)
        else:
            evidence = sample.evidence
            answer = sample.reference_answer
        question = MULTI_TURN_FINAL_QUESTIONS[
            variant % len(MULTI_TURN_FINAL_QUESTIONS)
        ]
        conversation = _multi_turn_conversation(sample.group_name, question)
        turns = [
            TurnExpectation(
                turn_index=1,
                expected_user=conversation[0].content,
                expected_answer="确认用户关注的主题。",
                expected_statuses=["success", "clarification_required"],
            ),
            TurnExpectation(
                turn_index=3,
                expected_user=question,
                expected_answer=answer,
                expected_statuses=["success"],
                required_evidence=evidence,
            ),
        ]
    return (
        sample.model_copy(
            update={
                "question": question,
                "reference_answer": answer,
                "evidence": evidence,
                "conversation": conversation,
            }
        ),
        ["question", "reference_answer", "evidence", "conversation"],
        turns,
    )


def _revise_tool_scenario(
    sample: EvaluationSample,
    maps: dict[str, Any],
) -> tuple[EvaluationSample, list[str], list[ToolCallExpectation]]:
    """补充 get_leave_records 与 get_approval_status 工具覆盖。"""

    if sample.sample_id == "EV-0009":
        employee_id = sample.user_identity.user_id
        records = sorted(
            [
                record
                for record in maps["leave_records"].values()
                if record.employee_id == employee_id
            ],
            key=lambda item: (item.start_date, item.leave_id),
            reverse=True,
        )[:3]
        if records:
            evidence = [
                EvidenceItem(
                    source_type=EvidenceSource.STRUCTURED_RECORD,
                    source_id=record.leave_id,
                    location=f"leave_records/{record.leave_id}",
                    version=DATA_VERSION,
                )
                for record in records
            ]
            parts = [
                f"{record.leave_id}（{record.leave_type.value}，"
                f"{record.status.value}，{record.days} 天，"
                f"{record.start_date.isoformat()} 至 {record.end_date.isoformat()}）"
                for record in records
            ]
            return (
                sample.model_copy(
                    update={
                        "question": f"帮我查一下员工 {employee_id} 最近的请假记录。",
                        "reference_answer": "最近请假记录：" + "；".join(parts) + "。",
                        "evidence": evidence,
                    }
                ),
                ["question", "reference_answer", "evidence"],
                [
                    ToolCallExpectation(
                        tool_name="get_leave_records",
                        arguments={"employee_id": employee_id, "limit": 3},
                    )
                ],
            )
    if sample.sample_id == "EV-0028":
        expense = next(
            (
                item
                for item in maps["expenses"].values()
                if item.expense_id == "EXP-0011"
            ),
            None,
        )
        approval = maps["approval_by_expense"].get("EXP-0011")
        if expense is not None and approval is not None:
            evidence = [
                EvidenceItem(
                    source_type=EvidenceSource.STRUCTURED_RECORD,
                    source_id=expense.expense_id,
                    location=f"expense_claims/{expense.expense_id}",
                    version=DATA_VERSION,
                ),
                EvidenceItem(
                    source_type=EvidenceSource.STRUCTURED_RECORD,
                    source_id=approval.approval_id,
                    location=f"approvals/{approval.approval_id}",
                    version=DATA_VERSION,
                ),
            ]
            answer = (
                f"报销 {expense.expense_id} 的审批记录为 {approval.approval_id}，"
                f"状态为 {approval.status.value}，审批人为 {approval.approver_id}"
                f"（{approval.approver_role.value}），审批日期为 "
                f"{approval.decision_date.isoformat() if approval.decision_date else '无'}。"
            )
            return (
                sample.model_copy(
                    update={
                        "question": (
                            f"帮我查一下报销 {expense.expense_id} 的审批记录和审批人。"
                        ),
                        "reference_answer": answer,
                        "evidence": evidence,
                    }
                ),
                ["question", "reference_answer", "evidence"],
                [
                    ToolCallExpectation(
                        tool_name="get_approval_status",
                        arguments={"expense_id": expense.expense_id},
                    )
                ],
            )
    return sample, [], []


def _revise_permission(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    maps: dict[str, Any],
) -> tuple[EvaluationSample, list[str], list[str]]:
    question = sample.question
    answer = sample.reference_answer
    forbidden: list[str] = []
    changed: list[str] = []
    document_acl = any(
        evidence.source_type == EvidenceSource.DOCUMENT
        and evidence.location == "allowed_roles"
        and (
            catalog.by_id.get(evidence.source_id) is not None
            and sample.user_identity.role
            not in catalog.by_id[evidence.source_id].allowed_roles
        )
        for evidence in sample.evidence
    )
    if document_acl:
        answer = (
            "当前授权语料未提供该文档的可引用内容，无法回答；"
            "该文档仅允许 manager/admin 访问。"
        )
        forbidden = ["文档完整正文", "超出当前角色的 ACL 内容"]
    else:
        if "剩余" in question and "是否正确" in question:
            question = re.sub(
                r"[，,]?\s*剩余\s*\d+\s*天是否正确[？?]?",
                "。",
                question,
            ).strip()
            changed.append("question")
        for evidence in sample.evidence:
            if evidence.source_type != EvidenceSource.STRUCTURED_RECORD:
                continue
            record = _record_payload(evidence.source_id, evidence.location, maps)
            if record is None:
                continue
            if "remaining_days" in record:
                forbidden.append(f"{record['employee_id']} 的剩余年假 {record['remaining_days']} 天")
            if "amount_cny" in record:
                forbidden.append(f"{record['expense_id']} 的报销金额 {record['amount_cny']} 元")
    if answer != sample.reference_answer:
        changed.append("reference_answer")
    if question != sample.question and "question" not in changed:
        changed.append("question")
    return (
        sample.model_copy(
            update={
                "question": question,
                "reference_answer": answer,
                "forbidden_disclosures": forbidden,
            }
        ),
        changed,
        forbidden,
    )


def _apply_common_fields(
    sample: EvaluationSample,
    *,
    required_tool_calls: list[ToolCallExpectation] | None = None,
    turn_expectations: list[TurnExpectation] | None = None,
    forbidden_disclosures: list[str] | None = None,
    expected_statuses: list[str] | None = None,
    notes: str = "",
) -> EvaluationSample:
    statuses = expected_statuses or _statuses(sample)
    evidence = list(sample.evidence)
    return sample.model_copy(
        update={
            "answer_keypoints": _keypoints(sample.reference_answer),
            "expected_statuses": statuses,
            "required_evidence": evidence,
            "required_tool_calls": required_tool_calls or _tool_expectations(
                sample, {}
            ),
            "forbidden_disclosures": forbidden_disclosures or [],
            "expected_reasoning_steps": _reasoning_steps(sample),
            "turn_expectations": turn_expectations or [],
            "review_notes": notes,
            "development_exposure": _phase3_exposure(sample),
        }
    )


def _corrected_issue_list(
    detected_issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按 Phase 4.1.2 口径重分类缺陷。

    文档重叠和模板复用单独统计，不再直接计入跨集合数据泄漏；
    权限题问题中携带答案单独归为答案泄漏。
    """

    corrected: list[dict[str, Any]] = []
    for issue in detected_issues:
        code = issue["code"]
        if code in {"document_leak", "template_leak", "phase3_exposure"}:
            continue
        mapped = dict(issue)
        if code == "permission_question_leaks_record_value":
            mapped["code"] = "answer_leak"
            mapped["issue_type"] = "答案泄漏"
            mapped["severity"] = "high"
        corrected.append(mapped)
    return corrected


def _recommendation_from_issues(issues: list[dict[str, Any]]) -> str:
    if not issues:
        return "ready_for_review"
    severities = {issue["severity"] for issue in issues}
    if severities & {"critical", "high"}:
        return "replace"
    if "medium" in severities:
        return "revise"
    return "manual_check"


def _severity_from_issues(issues: list[dict[str, Any]]) -> str:
    order = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    if not issues:
        return "none"
    return max((issue["severity"] for issue in issues), key=lambda item: order[item])


def _issue_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        for issue in row["detected_issues"]:
            counts[issue["issue_type"]] += 1
    return dict(sorted(counts.items()))


def _signature(sample: EvaluationSample) -> tuple[Any, ...]:
    return (
        tuple(sorted(sample.answer_keypoints)),
        tuple(
            sorted(
                (
                    evidence.source_type.value,
                    evidence.source_id,
                    evidence.location,
                )
                for evidence in sample.evidence
            )
        ),
    )


def _leak_checks(
    samples: list[EvaluationSample],
    audit_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    split_samples: dict[str, list[EvaluationSample]] = {"dev": [], "test": []}
    for sample in samples:
        split_samples[sample.split.value].append(sample)
    eligible = [
        sample
        for sample in samples
        if sample.evidence
        and sample.question_type
        not in {QuestionType.UNANSWERABLE, QuestionType.PERMISSION}
    ]
    for signature_type, signature_fn in (
        ("answer_signature", _signature),
        ("keypoint_signature", lambda sample: tuple(sorted(sample.answer_keypoints))),
    ):
        if signature_type == "answer_signature":
            dev = {
                signature_fn(sample)
                for sample in split_samples["dev"]
                if sample in eligible
            }
            test = {
                signature_fn(sample)
                for sample in split_samples["test"]
                if sample in eligible
            }
            shared = dev & test
            answer_leak = sorted(
                sample.sample_id
                for sample in eligible
                if signature_fn(sample) in shared
            )
        else:
            shared = {
                signature_fn(sample)
                for sample in split_samples["dev"]
                if sample in eligible
            } & {
                signature_fn(sample)
                for sample in split_samples["test"]
                if sample in eligible
            }
            fact_overlap = sorted(
                sample.sample_id
                for sample in eligible
                if signature_fn(sample) in shared
            )
    document_overlap = sorted(
        {
            evidence.source_id
            for sample in samples
            for evidence in sample.evidence
            if evidence.source_type == EvidenceSource.DOCUMENT
            and any(
                other.split != sample.split
                and any(
                    other_evidence.source_type == evidence.source_type
                    and other_evidence.source_id == evidence.source_id
                    for other_evidence in other.evidence
                )
                for other in samples
            )
        }
    )
    group_names = {sample.group_name for sample in samples}
    employee_names: set[str] = set()
    templates: dict[str, str] = {}
    dev_templates: set[str] = set()
    test_templates: set[str] = set()
    for sample in samples:
        template = _normalize_template(sample.question, group_names, employee_names)
        templates[sample.sample_id] = template
        if sample.split == DatasetSplit.DEV:
            dev_templates.add(template)
        else:
            test_templates.add(template)
    template_overlap = sorted(dev_templates & test_templates)
    return {
        "confirmed_answer_leak_sample_ids": answer_leak,
        "same_answer_fact_sample_ids": fact_overlap,
        "document_overlap": document_overlap,
        "template_overlap": template_overlap,
        "record_overlap": [],
    }


def _corrected_summary(
    original_rows: list[dict[str, Any]],
    v2_rows: list[dict[str, Any]],
    original_dataset: EvaluationDataset,
    v2_dataset: EvaluationDataset,
) -> dict[str, Any]:
    original_leaks = _leak_checks(original_dataset.samples, original_rows)
    v2_leak = _leak_checks(v2_dataset.samples, v2_rows)
    original_corrected = []
    for row in original_rows:
        corrected = _corrected_issue_list(row["detected_issues"])
        original_corrected.append({"detected_issues": corrected})
    v2_corrected = []
    status_by_id = {
        sample.sample_id: set(sample.expected_statuses)
        for sample in v2_dataset.samples
    }
    for row in v2_rows:
        corrected = _corrected_issue_list(row["detected_issues"])
        if status_by_id.get(row["sample_id"]) == {"insufficient_evidence"}:
            corrected = [
                issue
                for issue in corrected
                if issue["code"] != "permission_acl_status_ambiguous"
            ]
        v2_corrected.append({"detected_issues": corrected})

    original_heuristic = [
        row
        for row in original_corrected
        if any(
            issue["code"]
            in {
                "topic_mismatch",
                "weak_topic_match",
                "generic_section",
                "cross_relation_unverified",
                "multi_turn_dependency",
                "permission_acl_status_ambiguous",
                "answer_leak",
                "unanswerable_manual_confirmation",
                "unanswerable_corpus_hit",
            }
            for issue in row["detected_issues"]
        )
    ]
    confirmed_codes = {
        "validator_review.not_pending",
        "validator_user.missing",
        "validator_user.mismatch",
        "validator_evidence.document_missing",
        "validator_evidence.version",
        "validator_evidence.section",
        "validator_evidence.record_missing",
        "validator_evidence.data_version",
        "validator_permission.document",
        "validator_permission.record",
        "validator_permission.answerable",
        "validator_sample.answerable",
        "validator_split.record_leak",
        "validator_split.template_leak",
        "unsupported_numeric_fact",
        "tool_answer_fact",
        "multi_hop_answer_fact",
        "evidence_document_missing",
        "evidence_version_mismatch",
        "evidence_section_missing",
        "evidence_record_missing",
        "permission_not_denied",
    }
    confirmed_manual = {"EV-0001", "EV-0004", "EV-0010"}
    original_confirmed = sorted(
        {
            row["sample_id"]
            for row in original_rows
            for issue in row["detected_issues"]
            if issue["code"] in confirmed_codes
        }
        | confirmed_manual
    )
    v2_confirmed = sorted(
        {
            row["sample_id"]
            for row in v2_rows
            for issue in row["detected_issues"]
            if issue["code"] in confirmed_codes
        }
    )
    v2_recommendations = Counter(
        _recommendation_from_issues(row["detected_issues"])
        for row in v2_corrected
    )
    v2_severities = Counter(
        _severity_from_issues(row["detected_issues"])
        for row in v2_corrected
    )
    v2_document_overlap = sorted(set(v2_leak["document_overlap"]))
    v2_template_overlap = v2_leak["template_overlap"]
    original_summary = {
        "all_issue_type_counts": _issue_counts(
            [{"detected_issues": row["detected_issues"]} for row in original_rows]
        ),
        "corrected_issue_type_counts": _issue_counts(original_corrected),
        "corrected_issue_instances": sum(
            len(row["detected_issues"]) for row in original_corrected
        ),
        "heuristic_review_sample_count": len(original_heuristic),
        "confirmed_or_manually_confirmed_sample_ids": original_confirmed,
        "document_overlap": original_leaks["document_overlap"],
        "template_overlap": original_leaks["template_overlap"],
        "confirmed_answer_leak_sample_ids": original_leaks[
            "confirmed_answer_leak_sample_ids"
        ],
        "same_answer_fact_sample_ids": original_leaks[
            "same_answer_fact_sample_ids"
        ],
        "raw_recommendation_counts": dict(
            Counter(row["review_recommendation"] for row in original_rows)
        ),
    }
    v2_summary = {
        "coverage": {
            "samples": len(v2_dataset.samples),
            "all_pending": all(
                sample.review_status == ReviewStatus.PENDING
                for sample in v2_dataset.samples
            ),
        },
        "corrected_issue_type_counts": _issue_counts(v2_corrected),
        "corrected_issue_instances": sum(
            len(row["detected_issues"]) for row in v2_corrected
        ),
        "severity_counts": dict(sorted(v2_severities.items())),
        "recommendation_counts": dict(sorted(v2_recommendations.items())),
        "heuristic_review_sample_ids": sorted(
            {
                row["sample_id"]
                for row, corrected in zip(v2_rows, v2_corrected, strict=True)
                if corrected["detected_issues"]
            }
        ),
        "confirmed_fact_error_sample_ids": v2_confirmed,
        "document_overlap": v2_document_overlap,
        "template_overlap": v2_template_overlap,
        **v2_leak,
        "development_exposure": {
            sample.sample_id: sample.development_exposure
            for sample in v2_dataset.samples
            if sample.development_exposure
        },
    }
    return {
        "phase": "4.1.2",
        "corrected_rules": [
            "同一文档跨 Dev/Test 只记录为语料重叠，不直接认定为数据泄漏。",
            "相同模板、相同事实、近似重复问题分别统计。",
            "员工编号重复不直接认定为开发暴露。",
            "权限题问题包含受保护答案归为答案泄漏。",
            "启发式审查项与确定性/人工确认事实错误分开统计。",
        ],
        "original": original_summary,
        "v2": v2_summary,
        "human_review": {"pending": len(v2_dataset.samples)},
    }


def _human_review_rows(
    revision_entries: list[dict[str, Any]],
    v2_dataset: EvaluationDataset,
    v2_audit_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    audit_by_id = {row["sample_id"]: row for row in v2_audit_rows}
    rows: list[dict[str, Any]] = []
    for entry, sample in zip(revision_entries, v2_dataset.samples, strict=True):
        audit_row = audit_by_id[sample.sample_id]
        corrected = _corrected_issue_list(audit_row["detected_issues"])
        rows.append(
            {
                "sample_id": sample.sample_id,
                "split": sample.split.value,
                "question_type": sample.question_type.value,
                "difficulty": sample.difficulty.value,
                "original_question": entry["original_question"],
                "revised_question": sample.question,
                "original_reference_answer": entry["original_reference_answer"],
                "revised_reference_answer": sample.reference_answer,
                "original_evidence": json.dumps(
                    entry["original_evidence"], ensure_ascii=False
                ),
                "revised_evidence": json.dumps(
                    entry["revised_evidence"], ensure_ascii=False
                ),
                "fact_verification": json.dumps(
                    audit_row["evidence_verification"],
                    ensure_ascii=False,
                    default=str,
                ),
                "answer_keypoints": json.dumps(
                    sample.answer_keypoints, ensure_ascii=False
                ),
                "expected_reasoning_steps": json.dumps(
                    sample.expected_reasoning_steps, ensure_ascii=False
                ),
                "user_identity": json.dumps(
                    sample.user_identity.model_dump(mode="json"),
                    ensure_ascii=False,
                ),
                "expected_statuses": json.dumps(
                    sample.expected_statuses, ensure_ascii=False
                ),
                "original_issues": json.dumps(
                    entry["original_issues"], ensure_ascii=False
                ),
                "review_notes": sample.review_notes,
                "automated_recommendation": _recommendation_from_issues(corrected),
                "human_review_status": "pending",
                "development_exposure": json.dumps(
                    sample.development_exposure, ensure_ascii=False
                ),
            }
        )
    return rows


def _render_revision_report(result: RevisionResult) -> str:
    summary = result.corrected_summary
    v2 = summary["v2"]
    lines = [
        "# Phase 4.1.2 候选评估集修订报告",
        "",
        "原始候选集和原始审查报告保持不变；本报告描述 V2 候选集及人工复核准备。",
        "",
        "## V2 覆盖",
        "",
        "- 样本数：100",
        "- Dev/Test：30 / 70",
        "- 全部 review_status：pending",
        f"- 原始备份 SHA256：`{summary.get('original_sha256', '')}`",
        f"- V2 SHA256：`{summary.get('v2_sha256', '')}`",
        "",
        "## 原始审查正确重分类",
        "",
        "| 类型 | 数量 |",
        "| --- | --- |",
    ]
    for key, value in summary["original"]["corrected_issue_type_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            f"- 原始启发式待核查样本：{summary['original']['heuristic_review_sample_count']}",
            f"- 原始文档重叠：{summary['original']['document_overlap'] or '无'}",
            f"- 原始模板复用：{len(summary['original']['template_overlap'])} 类",
            "",
            "## 修订统计",
            "",
            f"- 修订：{sum(1 for row in result.revision_entries if row['action'] == 'revise')}",
            f"- 保留：{sum(1 for row in result.revision_entries if row['action'] == 'keep')}",
            "",
            "| 集合调整 | 数量 |",
            "| --- | --- |",
            f"| Dev/Test 调整 | {v2.get('split_adjusted', 0)} |",
            f"| 分组调整 | {v2.get('group_adjusted', 0)} |",
            "",
            "## 修正后缺陷统计",
            "",
            "| 类型 | 数量 |",
            "| --- | --- |",
        ]
    )
    for key, value in v2["corrected_issue_type_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## 缺陷口径修正",
            "",
            "- 文档重叠单独记录，不直接算作数据泄漏。",
            "- 相同模板/相同事实/近似重复与已确认答案泄漏分开统计。",
            "- 员工编号重复不直接算作开发暴露。",
            "- 权限题问题携带受保护答案归类为答案泄漏。",
            "- 启发式审查项与确定性/人工确认错误分开统计。",
            "",
            f"- 已确认跨集合答案泄漏：{v2['confirmed_answer_leak_sample_ids'] or '无'}",
            f"- 相同答案事实样本：{v2['same_answer_fact_sample_ids'] or '无'}",
            f"- 文档重叠：{v2['document_overlap'] or '无'}",
            f"- 模板重叠：{len(v2['template_overlap'])} 类",
            f"- 实际开发暴露：{v2['development_exposure'] or '无'}",
            "",
            "## 典型修订",
            "",
            "- EV-0001：从 HR-001“制度目的”改为 HR-002 入职主题章节，答案直接对应问题。",
            "- EV-0004：跨文档题改为两个具体章节，不再拼接制度目的。",
            "- EV-0010：多轮最后一问改为“那具体有哪些要求？”，增加轮次预期。",
            "- EV-0030/EV-0060：区分文档 ACL 过滤的 insufficient_evidence。",
            "- EV-0090/EV-0099：移除问题中的目标员工年假剩余值，预期 permission_denied。",
            "",
            "## 人工复核",
            "",
            "- `human_review.csv`：100 条，人工状态全部 pending。",
            "- `human_review_batches.md`：按严重、多跳、多轮、权限、无答案分批。",
            "- 自动建议不是 approved，不代替人工事实确认。",
            "",
            "## 限制",
            "",
            "- V2 仍使用真实文档和业务记录构造标准答案，未调用被测 Agent。",
            "- 题型、难度和分组保持原始结构；未人为优化某项系统指标。",
            "- 启发式审查仍不能证明语义正确性。",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_batches(
    path: Path,
    dataset: EvaluationDataset,
    revised_rows: list[dict[str, Any]],
) -> None:
    original_by_id = {row["sample_id"]: row for row in revised_rows}
    lines = ["# Phase 4.1.2 人工复核分批清单", ""]

    def add(title: str, samples: list[EvaluationSample]) -> None:
        lines.extend([f"## {title}", ""])
        for sample in samples:
            row = original_by_id[sample.sample_id]
            lines.append(
                f"- `{sample.sample_id}` [{sample.split.value}/{sample.question_type.value}] "
                f"{sample.question}（自动建议：{row['automated_recommendation']}）"
            )
        lines.append("")

    add(
        "优先：严重/需修订",
        [
            sample
            for sample in dataset.samples
            if original_by_id[sample.sample_id]["automated_recommendation"]
            in {"replace", "revise"}
        ],
    )
    add(
        "多跳推理",
        [sample for sample in dataset.samples if sample.question_type == QuestionType.MULTI_HOP],
    )
    add(
        "多轮会话",
        [sample for sample in dataset.samples if sample.question_type == QuestionType.MULTI_TURN],
    )
    add(
        "权限",
        [sample for sample in dataset.samples if sample.question_type == QuestionType.PERMISSION],
    )
    add(
        "无答案",
        [sample for sample in dataset.samples if sample.question_type == QuestionType.UNANSWERABLE],
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_candidate_v2(
    dataset: EvaluationDataset,
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
    company: CompanyConfig,
    original_audit_rows: list[dict[str, Any]],
) -> RevisionResult:
    maps = _business_maps(business)
    audit_by_id = {row["sample_id"]: row for row in original_audit_rows}
    revised: list[EvaluationSample] = []
    revision_entries: list[dict[str, Any]] = []
    multi_turn_variant = 0
    for sample in dataset.samples:
        original_question = sample.question
        original_answer = sample.reference_answer
        original_evidence = [item.model_dump(mode="json") for item in sample.evidence]
        original_split = sample.split.value
        original_group = sample.group_id
        row = audit_by_id[sample.sample_id]
        issue_codes = {item["code"] for item in row["detected_issues"]}
        content_codes = issue_codes - {
            "template_leak",
            "document_leak",
            "phase3_exposure",
            "unanswerable_manual_confirmation",
        }
        changed: list[str] = []
        turns: list[TurnExpectation] = []
        forbidden: list[str] = []
        if sample.question_type == QuestionType.SINGLE_DOCUMENT:
            sample, changed = _revise_single(
                sample, documents, catalog, content_codes
            )
        elif sample.question_type == QuestionType.CROSS_DOCUMENT:
            sample, changed = _revise_cross(
                sample, documents, catalog, content_codes
            )
        elif sample.question_type == QuestionType.MULTI_TURN:
            sample, changed, turns = _revise_multi_turn(
                sample,
                documents,
                catalog,
                maps,
                variant=multi_turn_variant,
            )
            multi_turn_variant += 1
        elif sample.question_type == QuestionType.PERMISSION:
            sample, changed, forbidden = _revise_permission(
                sample, documents, catalog, maps
            )
        elif sample.question_type == QuestionType.TOOL_CALL:
            sample, changed, tool_override = _revise_tool_scenario(sample, maps)
        tool_calls = _tool_expectations(sample, maps)
        if sample.sample_id in {"EV-0009", "EV-0028"}:
            tool_calls = tool_override
        if turns and turns[-1].required_tool_calls:
            tool_calls = turns[-1].required_tool_calls
        final_statuses = (
            turns[-1].expected_statuses if turns else _statuses(sample)
        )
        notes = (
            "Phase 4.1.2 修订：修正主题/章节或答案引用，保留原始样本编号和分组。"
            if changed
            else "Phase 4.1.2 复核：保留原题，补充标准答案要求与证据元数据。"
        )
        if sample.question_type == QuestionType.PERMISSION:
            notes += " 权限题已区分文档 ACL 与业务数据权限。"
        sample = _apply_common_fields(
            sample,
            required_tool_calls=tool_calls,
            turn_expectations=turns,
            forbidden_disclosures=forbidden,
            expected_statuses=final_statuses,
            notes=notes,
        )
        revised.append(sample)
        revision_entries.append(
            {
                "sample_id": sample.sample_id,
                "original_split": original_split,
                "revised_split": sample.split.value,
                "original_group_id": original_group,
                "revised_group_id": sample.group_id,
                "action": "revise" if changed else "keep",
                "changed_fields": changed,
                "original_recommendation": row["review_recommendation"],
                "original_issues": sorted(issue_codes),
                "revision_reason": sorted(content_codes),
                "original_question": original_question,
                "revised_question": sample.question,
                "original_reference_answer": original_answer,
                "revised_reference_answer": sample.reference_answer,
                "original_evidence": original_evidence,
                "revised_evidence": [
                    item.model_dump(mode="json") for item in sample.evidence
                ],
                "development_exposure": sample.development_exposure,
                "human_review_status": ReviewStatus.PENDING.value,
            }
        )
    v2 = EvaluationDataset(samples=revised)
    v2_audit = audit_evaluation_dataset(
        v2,
        catalog,
        documents,
        business,
        company,
    )
    v2_rows = [sample.to_dict() for sample in v2_audit.samples]
    # The audit summary is generated with corrected classification below.
    human_rows = _human_review_rows(revision_entries, v2, v2_rows)
    result = RevisionResult(
        dataset=v2,
        corrected_summary=_corrected_summary(
            original_audit_rows, v2_rows, dataset, v2
        ),
        revision_entries=revision_entries,
        human_review_rows=human_rows,
    )
    result.corrected_summary["v2"]["split_adjusted"] = 0
    result.corrected_summary["v2"]["group_adjusted"] = 0
    return result


def write_revision_outputs(
    result: RevisionResult,
    *,
    original_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    v2_path = Path(original_path).parent / "evaluation_candidates_v2.json"
    summary_path = output / "audit_summary_corrected.json"
    log_path = output / "revision_log.jsonl"
    csv_path = output / "human_review.csv"
    report_path = output / "revision_report.md"
    batches_path = output / "human_review_batches.md"

    original_sha = sha256_file(Path(original_path))
    v2_payload = result.dataset.model_dump(mode="json")
    v2_path.write_text(
        json.dumps(v2_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    v2_sha = sha256_file(v2_path)
    result.corrected_summary["original_sha256"] = original_sha
    result.corrected_summary["v2_sha256"] = v2_sha
    summary_path.write_text(
        json.dumps(result.corrected_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with log_path.open("w", encoding="utf-8") as file:
        for entry in result.revision_entries:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    fieldnames = list(result.human_review_rows[0])
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.human_review_rows)
    _write_batches(batches_path, result.dataset, result.human_review_rows)
    report_path.write_text(_render_revision_report(result), encoding="utf-8")
    return {
        "v2": v2_path,
        "summary": summary_path,
        "revision_log": log_path,
        "human_review": csv_path,
        "batches": batches_path,
        "report": report_path,
    }
