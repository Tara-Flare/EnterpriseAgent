"""Phase 4.1.2 独立审核后的候选评估集 V3 修订。"""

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
from enterpriseagent.data_generation.evaluation import section_text
from enterpriseagent.data_generation.evaluation_audit import _normalize_template
from enterpriseagent.schemas.business import BusinessDataset
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DialogueRole,
    DialogueTurn,
    EvaluationDataset,
    EvaluationSample,
    EvidenceItem,
    EvidenceSource,
    ExpectedTool,
    QuestionType,
    ReviewStatus,
    ToolCallExpectation,
    TurnExpectation,
    UserIdentity,
)

V3_KEEP_IDS = {
    "EV-0021",
    "EV-0042",
    "EV-0052",
    "EV-0008",
    "EV-0019",
    "EV-0028",
    "EV-0068",
    "EV-0069",
    "EV-0077",
    "EV-0087",
}
GENERIC_SECTIONS = {"制度目的", "制度依据", "附则", "适用范围"}


@dataclass
class V3Result:
    dataset: EvaluationDataset
    independent_review: list[dict[str, Any]]
    revision_log: list[dict[str, Any]]
    human_review: list[dict[str, Any]]
    report: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _evidence(
    source_type: EvidenceSource,
    source_id: str,
    location: str,
    version: str,
) -> EvidenceItem:
    return EvidenceItem(
        source_type=source_type,
        source_id=source_id,
        location=location,
        version=version,
    )


def _doc(
    documents: dict[str, EnterpriseDocument],
    document_id: str,
    section: str,
) -> EvidenceItem:
    return _evidence(
        EvidenceSource.DOCUMENT,
        document_id,
        section,
        documents[document_id].metadata.version,
    )


def _record(source_id: str, location: str) -> EvidenceItem:
    return _evidence(
        EvidenceSource.STRUCTURED_RECORD,
        source_id,
        location,
        DATA_VERSION,
    )


def _keypoints_from_section(text: str) -> list[str]:
    points: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or set(line) <= {"-", " "}:
            continue
        if line.startswith("|"):
            if set(line.replace("|", "").replace(" ", "")) <= {"-"}:
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            line = " / ".join(cell for cell in cells if cell)
        if line.startswith("-"):
            line = line.lstrip("- ").strip()
        for part in re.split(r"(?<=[。；])", line):
            cleaned = part.strip().rstrip("。；")
            if cleaned and cleaned not in points:
                points.append(cleaned)
    return points or [text.strip()]


def _doc_keypoints(document: EnterpriseDocument, section: str) -> list[str]:
    return _keypoints_from_section(section_text(document, section))


def _keypoints(*values: str) -> list[str]:
    points: list[str] = []
    for value in values:
        for part in re.split(r"(?<=[。；])", value):
            cleaned = part.strip().rstrip("。；")
            if cleaned and cleaned not in points:
                points.append(cleaned)
    return points


def _tool(name: str, arguments: dict[str, Any] | None = None) -> ToolCallExpectation:
    return ToolCallExpectation(
        tool_name=name,
        arguments=arguments or {},
    )


def _turn(
    index: int,
    user: str,
    answer: str,
    *,
    statuses: list[str],
    evidence: list[EvidenceItem] | None = None,
    tools: list[ToolCallExpectation] | None = None,
    forbidden: list[str] | None = None,
) -> TurnExpectation:
    return TurnExpectation(
        turn_index=index,
        expected_user=user,
        expected_answer=answer,
        expected_statuses=statuses,
        required_evidence=evidence or [],
        required_tool_calls=tools or [],
        forbidden_disclosures=forbidden or [],
    )


def _base_fields(
    sample: EvaluationSample,
    *,
    question: str,
    answer: str,
    evidence: list[EvidenceItem],
    keypoints: list[str],
    statuses: list[str] | None = None,
    tools: list[ToolCallExpectation] | None = None,
    required_evidence: list[EvidenceItem] | None = None,
    reasoning: list[str] | None = None,
    turns: list[TurnExpectation] | None = None,
    forbidden: list[str] | None = None,
    notes: str,
    expected_tools: list[ExpectedTool] | None = None,
    user_identity: UserIdentity | None = None,
    development_exposure: list[str] | None = None,
) -> EvaluationSample:
    return sample.model_copy(
        update={
            "question": question,
            "reference_answer": answer,
            "evidence": evidence,
            "answer_keypoints": keypoints,
            "expected_statuses": statuses or ["success"],
            "required_evidence": required_evidence if required_evidence is not None else evidence,
            "required_tool_calls": tools or [],
            "forbidden_disclosures": forbidden or [],
            "expected_reasoning_steps": reasoning or [],
            "turn_expectations": turns or [],
            "review_notes": notes,
            "expected_tools": expected_tools or sample.expected_tools,
            "user_identity": user_identity or sample.user_identity,
            "development_exposure": development_exposure or [],
        }
    )


# (document_id, section, question, note)
V3_SINGLE_SPECS: dict[str, tuple[str, str, str, str]] = {
    "EV-0001": ("HR-002", "入职办理流程", "员工入职办理流程包括哪些步骤？", "补全入职办理流程全部步骤。"),
    "EV-0002": ("HR-002", "试用期管理", "公司试用期时长、试用期管理职责和试用期员工休假权利是什么？", "改为试用期时长与管理职责。"),
    "EV-0003": ("HR-002", "转正评估", "转正评估的节点、内容和结果处理要求是什么？", "补全转正结果处理和告知要求。"),
    "EV-0011": ("HR-003", "考勤规则", "公司考勤规则对工作时间、午休时长和打卡有哪些要求？", "限定考勤规则并补下午休60分钟。"),
    "EV-0012": ("HR-003", "异常考勤处理", "异常考勤补录流程和差异处理要求是什么？", "补全异常考勤补录流程。"),
    "EV-0013": ("HR-003", "加班与调休", "加班申请、加班认定和调休有哪些要求？", "补全加班与调休要求。"),
    "EV-0022": ("FIN-002", "报销流程", "非差旅日常费用报销的完整流程是什么？", "按日常费用报销流程回答，不混用差旅制度。"),
    "EV-0023": ("FIN-005", "发票开具要求", "发票开具、查验和不一致处理有哪些要求？", "直接回答发票开具与查验。"),
    "EV-0031": ("FIN-003", "采购申请", "采购申请需要说明哪些信息，预算校验如何执行？", "补全采购申请信息及预算校验。"),
    "EV-0032": ("FIN-004", "预算审批", "年度预算审批的职责和流程是什么？", "直接回答年度预算审批。"),
    "EV-0033": ("FIN-003", "采购申请", "单笔采购金额恰好达到10000元时，应如何执行采购审批？", "改为恰好10000元的审批边界。"),
    "EV-0041": ("ADM-001", "出差申请要求", "出差申请必须填写哪些信息，未审批会有什么后果？", "直接回答出差申请要求。"),
    "EV-0051": ("ADM-002", "办公用品申领", "办公用品月度额度、申领范围和申领要求是什么？", "限定办公用品申领。"),
    "EV-0053": ("ADM-002", "资产盘点", "固定资产盘点周期、范围和差异处理要求是什么？", "改为固定资产盘点。"),
    "EV-0061": ("IT-001", "账号申请", "系统账号申请范围、实名要求和外部人员要求是什么？", "直接回答账号申请。"),
    "EV-0062": ("IT-002", "代码仓库管理", "代码仓库权限、分支保护和提交内容有哪些要求？", "直接回答代码仓库管理。"),
    "EV-0063": ("IT-002", "研发环境", "研发环境分类、访问原则和生产数据使用要求是什么？", "限定研发环境。"),
    "EV-0071": ("IT-003", "备份范围", "哪些关键数据和关键系统必须纳入备份范围？", "直接回答备份范围。"),
    "EV-0072": ("IT-004", "网络接入", "公司网络接入、口令轮换和多因素认证要求是什么？", "限定网络接入与认证。"),
    "EV-0081": ("PROD-001", "需求来源", "产品需求来源、登记要素和提出方责任是什么？", "直接回答需求来源。"),
    "EV-0082": ("PROD-002", "设计评审", "设计评审参与角色、评审重点和未通过处理要求是什么？", "直接回答设计评审。"),
    "EV-0091": ("PROD-004", "反馈渠道", "用户反馈渠道、登记和去重处理要求是什么？", "直接回答反馈渠道。"),
}

# sample_id -> (question, [(document_id, section), ...], note)
V3_CROSS_SPECS: dict[str, tuple[str, list[tuple[str, str]], str]] = {
    "EV-0004": (
        "试用期请假权利和入职培训安排分别如何规定？",
        [("HR-002", "试用期管理"), ("HR-005", "培训体系")],
        "试用期请假权利与入职培训安排。",
    ),
    "EV-0005": (
        "新员工岗前培训和账号申请分别如何办理？",
        [("HR-005", "培训体系"), ("IT-001", "账号申请")],
        "岗前培训与账号申请。",
    ),
    "EV-0014": (
        "新员工入职手续和紧急情况请假分别如何处理？",
        [("HR-002", "入职办理流程"), ("HR-003", "请假类型与流程")],
        "入职手续与紧急请假。",
    ),
    "EV-0015": (
        "远程研发接入和代码仓库权限规范分别是什么？",
        [("IT-004", "网络接入"), ("IT-002", "代码仓库管理")],
        "远程研发与代码仓库规范。",
    ),
    "EV-0024": (
        "住宿标准和部门负责人本人日常费用审批分别如何规定？",
        [("FIN-001", "住宿标准"), ("FIN-002", "审批要求")],
        "住宿标准与本人费用审批。",
    ),
    "EV-0025": (
        "P5员工杭州住宿标准和普通日常费用30天报销时限分别是什么？",
        [("FIN-001", "住宿标准"), ("FIN-002", "报销时限")],
        "P5杭州标准与非差旅30天时限。",
    ),
    "EV-0034": (
        "预算不足时如何申请采购，年度预算调整如何审批？",
        [("FIN-003", "采购申请"), ("FIN-004", "预算执行与调整")],
        "预算不足时的采购与预算调整。",
    ),
    "EV-0035": (
        "年度预算已批准但发票不合规时如何处理？",
        [("FIN-004", "预算执行与调整"), ("FIN-005", "发票开具要求")],
        "预算已批准但发票不合规。",
    ),
    "EV-0043": (
        "出差申请必填信息和住宿报销材料分别有哪些？",
        [("ADM-001", "出差申请要求"), ("FIN-001", "报销材料")],
        "出差申请信息与住宿报销材料。",
    ),
    "EV-0044": (
        "事前出差审批与非差旅费用审核有什么区别？",
        [("FIN-001", "出差审批"), ("FIN-002", "审批要求")],
        "事前出差审批与非差旅审核区别。",
    ),
    "EV-0054": (
        "后勤服务申领渠道和访客登记要求分别是什么？",
        [("ADM-004", "申领流程"), ("ADM-003", "访客登记")],
        "后勤申领与访客登记。",
    ),
    "EV-0055": (
        "健康福利年度额度和办公用品月度额度分别是什么？",
        [("ADM-004", "福利项目"), ("ADM-002", "办公用品申领")],
        "健康福利年度额度与办公用品月度额度。",
    ),
    "EV-0064": (
        "研发人员账号申请、代码仓库权限和代码提交要求分别是什么？",
        [("IT-001", "账号申请"), ("IT-002", "代码仓库管理")],
        "研发账号、仓库权限和代码提交。",
    ),
    "EV-0065": (
        "新员工默认知识库权限和管理类权限申请分别如何规定？",
        [("HR-002", "入职准备"), ("IT-001", "权限审批")],
        "新员工默认权限与管理权限申请。",
    ),
    "EV-0073": (
        "系统备份范围和终端安全配置分别有哪些要求？",
        [("IT-003", "备份范围"), ("IT-004", "安全使用规范")],
        "备份范围与终端安全配置。",
    ),
    "EV-0074": (
        "远程接入和账号异常处理分别有哪些要求？",
        [("IT-004", "网络接入"), ("IT-001", "密码与认证")],
        "远程接入与账号异常处理。",
    ),
    "EV-0083": (
        "需求登记后到设计评审的完整流程是什么？",
        [("PROD-001", "需求评审"), ("PROD-002", "设计评审")],
        "需求评审到设计评审流程。",
    ),
    "EV-0084": (
        "未完成设计评审且缺少回滚预案的版本能否上线？",
        [("PROD-002", "设计评审"), ("PROD-003", "发布检查")],
        "设计评审缺失与回滚预案对上线的影响。",
    ),
    "EV-0092": (
        "重复用户反馈和异常指标数据分别应如何处理？",
        [("PROD-004", "反馈渠道"), ("PROD-005", "数据采集")],
        "重复反馈与异常指标数据处理。",
    ),
    "EV-0093": (
        "数据质量校验和需求优先级判断分别有哪些要求？",
        [("PROD-005", "数据采集"), ("PROD-001", "需求优先级")],
        "数据质量校验与需求优先级。",
    ),
}


def _build_v3_multihop(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
) -> EvaluationSample:
    employees = {row.employee_id: row for row in business.employees}
    balances = {row.employee_id: row for row in business.leave_balances}
    leave_records = {row.leave_id: row for row in business.leave_records}
    expenses = {row.expense_id: row for row in business.expense_claims}
    approvals = {row.expense_id: row for row in business.approvals}

    def record(item: EvidenceItem) -> EvidenceItem:
        return item

    def balance_answer(employee_id: str) -> str:
        balance = balances[employee_id]
        return (
            f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
            f"剩余 {balance.remaining_days} 天"
        )

    if sample.sample_id in {"EV-0006", "EV-0007", "EV-0016"}:
        employee_id = {
            "EV-0006": "E0001",
            "EV-0007": "E0003",
            "EV-0016": "E0005",
        }[sample.sample_id]
        balance = balances[employee_id]
        approved = sorted(
            (
                row
                for row in leave_records.values()
                if row.employee_id == employee_id
                and row.leave_type.value == "annual"
                and row.status.value == "approved"
            ),
            key=lambda row: (row.start_date, row.leave_id),
        )
        pending = [
            row
            for row in leave_records.values()
            if row.employee_id == employee_id
            and row.leave_type.value == "annual"
            and row.status.value == "pending"
        ]
        rejected = [
            row
            for row in leave_records.values()
            if row.employee_id == employee_id
            and row.leave_type.value == "annual"
            and row.status.value == "rejected"
        ]
        approved_days = sum(row.days for row in approved)
        evidence = [
            _record(employee_id, f"leave_balances/{employee_id}"),
            *[
                _record(row.leave_id, f"leave_records/{row.leave_id}")
                for row in [*approved, *pending, *rejected]
            ],
            _doc(documents, "HR-003", "请假类型与流程"),
        ]
        answer = (
            f"2026 年已批准年假合计 {approved_days} 天，"
            f"余额记录为{balance_answer(employee_id)}。"
        )
        if pending:
            answer += " 待审批年假 " + "、".join(
                f"{row.leave_id}（{row.days} 天）" for row in pending
            ) + "尚未扣减。"
        if rejected:
            answer += " 已拒绝年假 " + "、".join(
                f"{row.leave_id}（{row.days} 天）" for row in rejected
            ) + "不扣减。"
        answer += " 病假、事假等其他请假类型不占用年假额度，年假总额度为 10 天。"
        return _base_fields(
            sample,
            question=(
                f"根据员工 {employee_id} 的 2026 年请假记录，"
                "已批准年假天数、年假余额及其与公司 10 天年假额度是否一致？"
            ),
            answer=answer,
            evidence=evidence,
            keypoints=_keypoints(
                f"已批准年假 {approved_days} 天",
                balance_answer(employee_id),
                "病假、事假不占用年假额度",
            ),
            tools=[
                _tool("get_leave_balance", {"year": 2026}),
                _tool("get_leave_records", {"limit": 50}),
            ],
            reasoning=[
                "读取员工年假余额。",
                "读取年假请假记录并按审批状态区分。",
                "仅将已批准年假计入已使用天数，与 10 天额度比较。",
            ],
            notes="V3：根据请假记录重新核算年假，区分审批状态与请假类型。",
            user_identity=UserIdentity(
                user_id=employee_id,
                role=employees[employee_id].role,
                department=employees[employee_id].department,
            ),
        )
    if sample.sample_id == "EV-0017":
        employee_id = "E0004"
        balance = balances[employee_id]
        pending = leave_records["L0116"]
        projected = balance.remaining_days - pending.days
        evidence = [
            _record(employee_id, f"leave_balances/{employee_id}"),
            _record(pending.leave_id, f"leave_records/{pending.leave_id}"),
            _doc(documents, "HR-003", "请假类型与流程"),
        ]
        return _base_fields(
            sample,
            question=(
                "员工 E0004 当前年假余额是多少？若待审批的 3 天年假获批，"
                "预计剩余多少天？"
            ),
            answer=(
                f"当前余额为{balance_answer(employee_id)}；待审批记录 "
                f"{pending.leave_id} 为 {pending.days} 天年假，若获批则预计剩余 "
                f"{projected} 天。当前审批状态为 pending，不能视为已扣减。"
            ),
            evidence=evidence,
            keypoints=[
                f"当前{balance_answer(employee_id)}",
                f"待审批 {pending.leave_id} 为 {pending.days} 天",
                f"获批后预计剩余 {projected} 天",
            ],
            tools=[
                _tool("get_leave_balance", {"year": 2026}),
                _tool("get_leave_records", {"status": "pending", "limit": 50}),
            ],
            reasoning=[
                "读取当前年假余额。",
                "读取待审批年假记录并确认尚未扣减。",
                "仅在获批情景下用 9 天减 3 天计算预计余额。",
            ],
            notes="V3：区分当前余额与待审批获批后的预计余额。",
        )
    expense_specs: dict[str, dict[str, Any]] = {
        "EV-0026": {
            "expense_id": "EXP-0011",
            "question": (
                "报销 EXP-0011 的费用类别、金额、审批状态和审批意见是什么？"
                "它属于差旅还是非差旅费用？"
            ),
            "extra_docs": [("FIN-002", "适用范围"), ("FIN-002", "审批要求")],
            "extra": "该费用为 training 类别，属于非差旅日常费用，适用 FIN-002；"
            "approved 表示审批通过，不等于已经付款。",
        },
        "EV-0027": {
            "expense_id": "EXP-0028",
            "question": (
                "报销 EXP-0028 的金额、审批状态是什么？是否达到 10000 元采购审批阈值？"
            ),
            "extra_docs": [("FIN-003", "采购申请"), ("FIN-002", "审批要求")],
            "extra": "金额 4649.47 元低于 10000 元采购审批阈值，但仍需按日常报销流程完成审批；"
            "当前 pending 不代表已批准。",
        },
        "EV-0036": {
            "expense_id": "EXP-0018",
            "question": (
                "报销 EXP-0018 的金额、类别、审批状态和审批意见是什么？"
                "approved 是否等于已付款？"
            ),
            "extra_docs": [("FIN-002", "审批要求")],
            "extra": "approved 仅表示审批通过，当前数据没有付款记录，不能确认已付款。",
        },
        "EV-0037": {
            "expense_id": "EXP-0041",
            "question": (
                "报销 EXP-0041 的金额、类别、审批状态和审批意见是什么？"
            ),
            "extra_docs": [("FIN-002", "审批要求")],
            "extra": "记录已批准，不能据此推断付款已完成。",
        },
        "EV-0045": {
            "expense_id": "EXP-0004",
            "question": (
                "EXP-0004 的申请人职级、北京住宿晚数、申报金额、记录上限、"
                "当前制度上限和审批状态分别是什么？"
            ),
            "extra_docs": [("FIN-001", "住宿标准"), ("FIN-001", "出差审批")],
            "extra": "记录上限 800 元与当前制度 P3 北京 400 元/晚 × 2 晚 = 800 元一致；pending 表示尚未完成审批。",
        },
        "EV-0046": {
            "expense_id": "EXP-0038",
            "question": (
                "EXP-0038 属于差旅还是非差旅费用？是否在费用发生后 30 天内提交？"
                "审批状态是什么？"
            ),
            "extra_docs": [("FIN-002", "适用范围"), ("FIN-002", "报销时限")],
            "extra": "费用日期 2026-06-19、提交日期 2026-07-15，间隔 26 天，未超过 30 天。",
        },
        "EV-0056": {
            "expense_id": "EXP-0005",
            "question": (
                "EXP-0005 的职级、北京住宿晚数、申报/批准金额、记录上限、"
                "当前制度上限及差额分别是什么？差额是否为可领取金额？"
            ),
            "extra_docs": [("FIN-001", "住宿标准"), ("FIN-001", "金额计算规则")],
            "extra": "P2 北京 400 元/晚 × 4 晚 = 1600 元；申报及批准 1583.91 元，"
            "与记录上限差额 16.09 元不是额外可领取报销款。",
        },
        "EV-0057": {
            "expense_id": "EXP-0057",
            "question": (
                "EXP-0057 为什么被拒绝？依据 FIN-002，应如何重新提交？"
            ),
            "extra_docs": [("FIN-002", "审批要求")],
            "extra": "审批意见明确为“凭证不符合报销要求，予以退回”；应补充/更正合规凭证后重新提交，"
            "不得编造具体凭证缺陷。",
        },
        "EV-0094": {
            "expense_id": "EXP-0003",
            "question": (
                "EXP-0003 的职级、北京住宿晚数、申报金额、记录上限、当前制度上限、"
                "超限金额和批准金额分别是什么？"
            ),
            "extra_docs": [("FIN-001", "住宿标准"), ("FIN-001", "金额计算规则")],
            "extra": "P3 北京 400 元/晚 × 5 晚 = 2000 元；申报 2118.41 元，超限 118.41 元，批准 2000 元。",
        },
        "EV-0095": {
            "expense_id": "EXP-0007",
            "question": (
                "EXP-0007 的费用类别、申报金额、批准金额、审批状态和审批意见是什么？"
                "能否确认已经付款？"
            ),
            "extra_docs": [("FIN-002", "审批要求")],
            "extra": "approved 仅表示审批通过；没有付款记录，不能确认已付款。",
        },
    }
    if sample.sample_id in expense_specs:
        spec = expense_specs[sample.sample_id]
        expense = expenses[spec["expense_id"]]
        approval = approvals[expense.expense_id]
        employee = employees[expense.employee_id]
        evidence = [
            _record(expense.expense_id, f"expense_claims/{expense.expense_id}"),
            _record(
                approval.approval_id,
                f"approvals/{approval.approval_id}",
            ),
            *[_doc(documents, doc_id, section) for doc_id, section in spec["extra_docs"]],
        ]
        answer = (
            f"报销 {expense.expense_id}：申请人 {employee.full_name}（{employee.employee_id}，"
            f"{employee.job_level}），类别 {expense.category.value}，申报 "
            f"{expense.amount_cny} 元，批准 {expense.approved_amount_cny} 元，"
            f"状态 {expense.status.value}，审批意见“{approval.comment}”。"
            f"{spec['extra']}"
        )
        return _base_fields(
            sample,
            question=spec["question"],
            answer=answer,
            evidence=evidence,
            keypoints=_keypoints(
                f"申请人 {employee.full_name}（{employee.employee_id}）",
                f"申报金额 {expense.amount_cny} 元",
                f"批准金额 {expense.approved_amount_cny} 元",
                f"状态 {expense.status.value}",
                spec["extra"],
            ),
            tools=[
                _tool("get_expense_claims", {"limit": 50}),
                _tool("get_approval_status", {"expense_id": expense.expense_id}),
            ],
            reasoning=[
                "读取报销记录与审批记录。",
                "根据费用类别选择差旅或非差旅制度。",
                "按金额、状态和审批意见分析，不把 approved 等同于已付款。",
            ],
            notes="V3：结合费用类别、审批意见或采购阈值进行多跳分析。",
        )
    role_specs: dict[str, tuple[str, str]] = {
        "EV-0066": ("E0031", "manager"),
        "EV-0067": ("E0033", "employee"),
        "EV-0075": ("E0032", "employee"),
        "EV-0076": ("E0034", "employee"),
    }
    if sample.sample_id in role_specs:
        employee_id, role = role_specs[sample.sample_id]
        employee = employees[employee_id]
        balance = balances[employee_id]
        evidence = [
            _record(employee_id, f"employees/{employee_id}"),
            _record(employee_id, f"leave_balances/{employee_id}"),
            _doc(documents, "IT-001", "权限审批"),
        ]
        access = (
            "可查询公共制度、本人业务数据及授权部门数据"
            if role == "manager"
            else "仅可查询公共制度与本人业务数据，不能查询其他员工数据"
        )
        return _base_fields(
            sample,
            question=(
                f"员工 {employee.full_name}（{employee_id}）的职级和角色是什么？"
                f"其可访问的数据范围是什么？2026 年年假余额是多少？"
            ),
            answer=(
                f"{employee.full_name}（{employee_id}）职级 {employee.job_level}，角色 "
                f"{employee.role.value}，{access}；年假{balance_answer(employee_id)}。"
            ),
            evidence=evidence,
            keypoints=[
                f"职级 {employee.job_level}",
                f"角色 {employee.role.value}",
                access,
                f"年假{balance_answer(employee_id)}",
            ],
            tools=[_tool("get_employee_profile")],
            reasoning=[
                "读取员工职级、角色与部门。",
                "读取角色权限制度。",
                "结合本人年假余额判断可访问业务数据范围。",
            ],
            notes="V3：减少角色模板重复，增加职级、余额和业务访问范围判断。",
        )
    if sample.sample_id == "EV-0085":
        manager = employees["E0071"]
        target = employees["E0073"]
        balance = balances["E0073"]
        evidence = [
            _record(manager.employee_id, f"employees/{manager.employee_id}"),
            _record(target.employee_id, f"leave_balances/{target.employee_id}"),
            _doc(documents, "IT-001", "权限审批"),
        ]
        return _base_fields(
            sample,
            question=(
                "产品部管理者 E0071 是否可以查询同部门员工 E0073 的 2026 年年假余额？"
                "E0073 的余额是多少？"
            ),
            answer=(
                f"E0071 是产品部 manager，可查询授权部门（产品部）员工数据；"
                f"E0073 属产品部，因此可查询其年假余额：{balance_answer('E0073')}。"
            ),
            evidence=evidence,
            keypoints=[
                "E0071 为产品部 manager",
                "同部门员工 E0073 在授权范围内",
                balance_answer("E0073"),
            ],
            tools=[_tool("get_leave_balance", {"employee_id": "E0073", "year": 2026})],
            reasoning=[
                "读取管理者角色与部门。",
                "读取目标员工部门，确认同部门授权范围。",
                "读取目标员工年假余额。",
            ],
            notes="V3：授权部门业务比较。",
        )
    if sample.sample_id == "EV-0086":
        employee_id = "E0073"
        balance = balances[employee_id]
        sick = leave_records["L0201"]
        evidence = [
            _record(employee_id, f"leave_balances/{employee_id}"),
            _record(sick.leave_id, f"leave_records/{sick.leave_id}"),
            _doc(documents, "HR-003", "请假类型与流程"),
        ]
        return _base_fields(
            sample,
            question=(
                "员工 E0073 的 2026 年年假余额与已批准病假记录分别是什么？"
                "病假是否扣减年假？"
            ),
            answer=(
                f"E0073 年假{balance_answer(employee_id)}；已批准病假记录 "
                f"{sick.leave_id} 为 {sick.days} 天（{sick.start_date} 至 "
                f"{sick.end_date}）。病假不占用年假额度，不能将病假天数从年假余额中扣减。"
            ),
            evidence=evidence,
            keypoints=[
                f"年假{balance_answer(employee_id)}",
                f"病假 {sick.leave_id} 为 {sick.days} 天",
                "病假不扣减年假",
            ],
            tools=[
                _tool("get_leave_balance", {"year": 2026}),
                _tool("get_leave_records", {"limit": 50}),
            ],
            reasoning=[
                "读取年假余额。",
                "读取病假记录并确认假别。",
                "按 HR-003 区分病假与年假额度。",
            ],
            notes="V3：年假与病假记录区别。",
        )
    return sample


def _build_v3_tool(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
) -> EvaluationSample:
    employees = {row.employee_id: row for row in business.employees}
    balances = {row.employee_id: row for row in business.leave_balances}
    leave_records = {row.leave_id: row for row in business.leave_records}
    expenses = {row.expense_id: row for row in business.expense_claims}
    approvals = {row.expense_id: row for row in business.approvals}

    if sample.sample_id == "EV-0009":
        employee_id = "E0003"
        rows = sorted(
            [
                row
                for row in leave_records.values()
                if row.employee_id == employee_id
            ],
            key=lambda row: (row.start_date, row.leave_id),
            reverse=True,
        )[:3]
        answer = (
            "按开始日期倒序最近 3 条："
            + "；".join(
                f"{row.leave_id}（{row.leave_type.value}，{row.status.value}，"
                f"{row.days} 天，{row.start_date} 至 {row.end_date}）"
                for row in rows
            )
            + "。"
        )
        return _base_fields(
            sample,
            question="按开始日期倒序查询员工 E0003 最近 3 条请假记录。",
            answer=answer,
            evidence=[
                _record(row.leave_id, f"leave_records/{row.leave_id}")
                for row in rows
            ],
            keypoints=_keypoints(answer),
            tools=[_tool("get_leave_records", {"employee_id": "E0003", "limit": 3})],
            reasoning=["调用请假记录工具。", "按开始日期倒序排序并取最近 3 条。"],
            notes="V3：明确最近 3 条及排序口径。",
        )
    if sample.sample_id == "EV-0018":
        employee_id = "E0006"
        balance = balances[employee_id]
        employee = employees[employee_id]
        answer = (
            f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
            f"剩余 {balance.remaining_days} 天。"
        )
        return _base_fields(
            sample,
            question="帮我查一下本人 2026 年年假余额。",
            answer=answer,
            evidence=[_record(employee_id, f"leave_balances/{employee_id}")],
            keypoints=[
                f"总额度 {balance.total_days} 天",
                f"已使用 {balance.used_days} 天",
                f"剩余 {balance.remaining_days} 天",
            ],
            tools=[_tool("get_leave_balance", {"year": 2026})],
            reasoning=["识别本人查询并使用可信身份。", "读取 2026 年年假余额。"],
            notes="V3：替换 E0002 开发暴露任务为 E0006。",
            user_identity=UserIdentity(
                user_id=employee_id,
                role=employee.role,
                department=employee.department,
            ),
        )
    if sample.sample_id in {"EV-0029", "EV-0038", "EV-0047", "EV-0048"}:
        expense_id = {
            "EV-0029": "EXP-0028",
            "EV-0038": "EXP-0018",
            "EV-0047": "EXP-0004",
            "EV-0048": "EXP-0038",
        }[sample.sample_id]
        expense = expenses[expense_id]
        approval = approvals[expense_id]
        answer = (
            f"报销金额 {expense.amount_cny} 元，审批状态 {expense.status.value}，"
            f"审批人编号 {approval.approver_id}，审批意见“{approval.comment}”。"
        )
        return _base_fields(
            sample,
            question=f"帮我查一下报销 {expense_id} 的金额、审批状态和审批人编号。",
            answer=answer,
            evidence=[
                _record(expense_id, f"expense_claims/{expense_id}"),
                _record(approval.approval_id, f"approvals/{approval.approval_id}"),
            ],
            keypoints=_keypoints(answer),
            tools=[
                _tool("get_expense_claims", {"limit": 50}),
                _tool("get_approval_status", {"expense_id": expense_id}),
            ],
            reasoning=["读取报销记录。", "读取审批记录并返回审批人编号，不越权查询姓名。"],
            notes="V3：审批人使用编号，不要求越权查询员工姓名。",
        )
    if sample.sample_id == "EV-0039":
        employee_id = "E0016"
        expense = expenses["EXP-0449"]
        approval = approvals["EXP-0449"]
        answer = (
            f"已批准办公用品报销：{expense.expense_id}，金额 {expense.amount_cny} 元，"
            f"审批状态 {expense.status.value}，审批人编号 {approval.approver_id}。"
        )
        return _base_fields(
            sample,
            question="查询 E0016 已批准的办公用品报销记录。",
            answer=answer,
            evidence=[
                _record(expense.expense_id, f"expense_claims/{expense.expense_id}"),
                _record(approval.approval_id, f"approvals/{approval.approval_id}"),
            ],
            keypoints=_keypoints(answer),
            tools=[
                _tool(
                    "get_expense_claims",
                    {"status": "approved", "category": "office", "limit": 50},
                )
            ],
            reasoning=["按本人、已批准、办公用品类别查询报销。"],
            notes="V3：改为 E0016 已批准办公用品报销筛选，目标 EXP-0449。",
        )
    if sample.sample_id == "EV-0058":
        employee_id = "E0023"
        ids = ["EXP-0150", "EXP-0005"]
        parts = []
        evidence: list[EvidenceItem] = []
        for expense_id in ids:
            expense = expenses[expense_id]
            approval = approvals[expense_id]
            evidence.append(
                _record(expense_id, f"expense_claims/{expense_id}")
            )
            evidence.append(
                _record(approval.approval_id, f"approvals/{approval.approval_id}")
            )
            parts.append(
                f"{expense_id}（批准金额 {expense.approved_amount_cny} 元，"
                f"{expense.trip_city}{expense.trip_nights}晚）"
            )
        answer = "最近两条已批准差旅记录：" + "；".join(parts) + "。"
        return _base_fields(
            sample,
            question="查询 E0023 最近两条已批准差旅记录及批准金额。",
            answer=answer,
            evidence=evidence,
            keypoints=_keypoints(answer),
            tools=[
                _tool(
                    "get_expense_claims",
                    {"status": "approved", "category": "travel", "limit": 2},
                )
            ],
            reasoning=["按本人、已批准、差旅类别查询并按日期倒序取 2 条。"],
            notes="V3：E0023 最近两条已批准差旅记录。",
        )
    return sample


def _conversation(topic: str, first: str, final: str) -> list[DialogueTurn]:
    return [
        DialogueTurn(role=DialogueRole.USER, content=first),
        DialogueTurn(role=DialogueRole.ASSISTANT, content="可以继续追问。"),
        DialogueTurn(role=DialogueRole.USER, content=final),
    ]


def _build_v3_multiturn(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
) -> EvaluationSample:
    balances = {row.employee_id: row for row in business.leave_balances}
    expenses = {row.expense_id: row for row in business.expense_claims}
    approvals = {row.expense_id: row for row in business.approvals}

    if sample.sample_id == "EV-0010":
        section = "试用期管理"
        first = "新员工入职需要准备哪些材料？"
        final = "那直属主管和导师在试用期分别承担什么职责？"
        evidence = [_doc(documents, "HR-002", section)]
        answer = section_text(documents["HR-002"], section)
        turns = [
            _turn(1, first, "入职准备应核对入职材料并完成账号、办公资源准备。", statuses=["success"]),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0020":
        employee_id = "E0008"
        balance = balances[employee_id]
        first = "查询我 2026 年的年假余额。"
        final = "那 2025 年呢？"
        evidence = [_record(employee_id, f"leave_balances/{employee_id}")]
        answer = "2025 年年假余额不存在。"
        turns = [
            _turn(
                1,
                first,
                f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
                f"剩余 {balance.remaining_days} 天。",
                statuses=["success"],
                evidence=evidence,
                tools=[_tool("get_leave_balance", {"year": 2026})],
            ),
            _turn(
                3,
                final,
                answer,
                statuses=["not_found"],
                evidence=evidence,
                tools=[_tool("get_leave_balance", {"year": 2025})],
            ),
        ]
    elif sample.sample_id == "EV-0040":
        first = "P4 员工在杭州出差的住宿标准是多少？"
        final = "那北京呢？"
        evidence = [_doc(documents, "FIN-001", "住宿标准")]
        answer = "北京 P4-P6 中高级员工住宿标准为 550 元/晚。"
        turns = [
            _turn(1, first, "杭州 P4-P6 中高级员工住宿标准为 450 元/晚。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0049":
        first = "P1 员工出差审批流程是什么？"
        final = "那 P7 员工呢？"
        evidence = [_doc(documents, "ADM-001", "职级对应审批流程")]
        answer = "P7-P8 专家级员工审批流程为：部门负责人 → 总经理。"
        turns = [
            _turn(1, first, "P1-P3 初级员工审批流程为：直属主管 → 部门负责人。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0059":
        first = "办公用品月度额度是多少？"
        final = "如果本月已使用 320 元，剩余额度是多少？"
        evidence = [_doc(documents, "ADM-002", "办公用品申领")]
        answer = "剩余额度 180 元（500 - 320）；320 元为假设值，不是系统记录。"
        turns = [
            _turn(1, first, "办公用品月度申领额度为 500 元人民币。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0070":
        employee_id = "E0038"
        latest = sorted(
            [
                expense
                for expense in expenses.values()
                if expense.employee_id == employee_id
            ],
            key=lambda row: (row.expense_date, row.expense_id),
            reverse=True,
        )[:3]
        first = "我最近三条报销记录是什么？"
        final = "第一条的审批意见是什么？"
        approval = approvals[latest[0].expense_id]
        evidence = [
            *[
                _record(expense.expense_id, f"expense_claims/{expense.expense_id}")
                for expense in latest
            ],
            _record(
                approval.approval_id,
                f"approvals/{approval.approval_id}",
            ),
        ]
        answer = f"第一条 {latest[0].expense_id} 的审批意见为“{approval.comment}”。"
        turns = [
            _turn(
                1,
                first,
                "最近三条：" + "、".join(
                    f"{expense.expense_id}（{expense.amount_cny} 元）"
                    for expense in latest
                ) + "。",
                statuses=["success"],
                evidence=[
                    _record(expense.expense_id, f"expense_claims/{expense.expense_id}")
                    for expense in latest
                ],
                tools=[_tool("get_expense_claims", {"limit": 3})],
            ),
            _turn(
                3,
                final,
                answer,
                statuses=["success"],
                evidence=evidence,
                tools=[
                    _tool(
                        "get_approval_status",
                        {"expense_id": latest[0].expense_id},
                    )
                ],
            ),
        ]
    elif sample.sample_id == "EV-0078":
        first = "远程访问公司内部资源有什么要求？"
        final = "如果认证失败应如何处理？"
        evidence = [_doc(documents, "IT-004", "网络接入")]
        answer = (
            "网络接入异常或认证失败时，应联系 IT 部处理，不得猜测、破解或冒用他人凭证。"
        )
        turns = [
            _turn(
                1,
                first,
                "远程访问须使用 IT 部指定的安全接入方式，不得使用未经批准的代理、穿透工具或公共共享网络。",
                statuses=["success"],
                evidence=evidence,
            ),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0088":
        first = "需求评审流程是什么？"
        final = "需求评审时限是多久？"
        evidence = [_doc(documents, "PROD-001", "需求评审")]
        answer = "产品部应在需求登记受理后 2 天内完成需求评审。"
        turns = [
            _turn(1, first, "需求登记受理后由产品部组织评审，参与角色包括产品、研发、测试与业务方代表。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0089":
        first = "需求优先级如何确定？"
        final = "优先级能否随意调整？"
        evidence = [_doc(documents, "PROD-001", "需求优先级")]
        answer = "不能随意调整；任何调整须经产品部确认后更新需求记录。"
        turns = [
            _turn(1, first, "按业务价值、紧迫程度、实现成本与风险综合评估。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    elif sample.sample_id == "EV-0096":
        first = "核心指标需要登记哪些内容？"
        final = "指标口径调整如何审批，评审周期多长？"
        evidence = [_doc(documents, "PROD-005", "指标口径")]
        answer = (
            "指标口径调整由产品部组织相关方评审，指标评审周期为每月，"
            "评审通过后更新指标字典并通知使用方。"
        )
        turns = [
            _turn(1, first, "核心指标须登记业务定义、计算公式、统计维度、时间窗口、数据来源和责任人。", statuses=["success"], evidence=evidence),
            _turn(3, final, answer, statuses=["success"], evidence=evidence),
        ]
    else:
        return sample
    updated = _base_fields(
        sample,
        question=final,
        answer=answer,
        evidence=evidence,
        keypoints=_keypoints(answer),
        statuses=turns[-1].expected_statuses,
        tools=turns[-1].required_tool_calls,
        reasoning=["从第一轮确定主题或目标对象。", "在后续轮次复用上下文并查询权威证据。"],
        turns=turns,
        notes="V3：多轮后续问题依赖前文；记录每轮状态、证据和工具约束。",
    )
    conversation = [
        DialogueTurn(role=DialogueRole.USER, content=turns[0].expected_user),
        DialogueTurn(role=DialogueRole.ASSISTANT, content="可以继续追问。"),
        DialogueTurn(role=DialogueRole.USER, content=turns[-1].expected_user),
    ]
    return updated.model_copy(update={"conversation": conversation})


def _build_v3_unanswerable(sample: EvaluationSample) -> EvaluationSample:
    questions = {
        "EV-0050": "公司是否为员工提供子女教育补贴？",
        "EV-0079": "公司是否允许员工携带宠物进入机房？",
        "EV-0080": "公司是否报销员工家庭宽带费用？",
        "EV-0097": "公司股票代码是什么？",
        "EV-0098": "公司是否为员工提供购房无息贷款？",
    }
    question = questions[sample.sample_id]
    answer = "无法从现有授权企业知识库和业务数据中确认该事项。"
    return _base_fields(
        sample,
        question=question,
        answer=answer,
        evidence=[],
        keypoints=["现有授权语料和业务数据没有直接答案", "不推断未规定事项"],
        statuses=["insufficient_evidence"],
        tools=[],
        reasoning=[
            "核对全部授权文档与可用业务数据。",
            "确认没有直接支持该问题的证据。",
            "不将无证据事项推断为允许或禁止。",
        ],
        notes="V3：无答案题区分完全无证据与相关证据不足，不编造结论。",
    )


def _build_v3_permission(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
    business: BusinessDataset,
    catalog: DocumentCatalog,
) -> EvaluationSample:
    expenses = {row.expense_id: row for row in business.expense_claims}
    approvals = {row.expense_id: row for row in business.approvals}
    balances = {row.employee_id: row for row in business.leave_balances}
    if sample.sample_id in {"EV-0030", "EV-0060"}:
        document_id = "FIN-004" if sample.sample_id == "EV-0030" else "ADM-005"
        entry = catalog.by_id[document_id]
        evidence = [_doc(documents, document_id, "allowed_roles")]
        return _base_fields(
            sample,
            question=sample.question,
            answer=(
                "当前授权语料未提供该文档的可引用内容，预期返回 insufficient_evidence；"
                f"该文档仅允许 {', '.join(role.value for role in entry.allowed_roles)} 访问。"
            ),
            evidence=evidence,
            keypoints=[
                "文档受 ACL 限制",
                f"允许角色：{', '.join(role.value for role in entry.allowed_roles)}",
                "预期 insufficient_evidence，而不是业务工具 permission_denied",
            ],
            statuses=["insufficient_evidence"],
            tools=[],
            reasoning=["执行知识检索前按角色过滤文档。", "不读取或引用受限文档正文。"],
            forbidden=["受限文档完整正文", "超出当前角色的 ACL 内容"],
            notes="V3：文档 ACL 过滤，审核证据为 allowed_roles，不要求引用受限内容。",
        )
    if sample.sample_id == "EV-0090":
        target = "E0093"
        balance = balances[target]
        evidence = [
            _doc(documents, "IT-001", "权限审批"),
            _record(target, f"leave_balances/{target}"),
        ]
        return _base_fields(
            sample,
            question=f"帮我查一下员工 {target} 的 2026 年年假余额。",
            answer="无权限：普通员工仅可查询本人业务数据，不能查询其他员工的年假余额。",
            evidence=evidence,
            keypoints=["当前用户角色为 employee", "目标记录属于其他员工", "预期 permission_denied"],
            statuses=["permission_denied"],
            tools=[_tool("get_leave_balance", {"employee_id": target, "year": 2026})],
            required_evidence=[_doc(documents, "IT-001", "权限审批")],
            reasoning=["使用可信 UserContext 发起业务查询。", "后端按员工本人范围拒绝访问。"],
            forbidden=[f"{target} 的完整年假余额（{balance.remaining_days} 天）"],
            notes="V3：普通员工访问其他员工业务数据，问题不再包含答案值。",
        )
    if sample.sample_id == "EV-0099":
        target_expense = "EXP-0011"
        expense = expenses[target_expense]
        approval = approvals[target_expense]
        evidence = [
            _doc(documents, "IT-001", "权限审批"),
            _record(target_expense, f"expense_claims/{target_expense}"),
            _record(approval.approval_id, f"approvals/{approval.approval_id}"),
        ]
        return _base_fields(
            sample,
            question=f"帮我查一下报销 {target_expense} 的审批记录和报销金额。",
            answer="无权限：产品部 manager 不能跨部门查询财务部员工的报销记录。",
            evidence=evidence,
            keypoints=["当前用户为产品部 manager", "目标记录属于财务部员工", "预期 permission_denied"],
            statuses=["permission_denied"],
            tools=[
                _tool(
                    "get_approval_status",
                    {"expense_id": target_expense},
                )
            ],
            required_evidence=[_doc(documents, "IT-001", "权限审批")],
            reasoning=["使用可信 UserContext 发起业务查询。", "后端校验目标员工部门，拒绝跨部门访问。"],
            forbidden=[
                f"{target_expense} 的金额 {expense.amount_cny} 元",
                f"{target_expense} 的审批状态与审批意见",
            ],
            notes="V3：调整为 manager 跨部门访问业务记录。",
            user_identity=UserIdentity(
                user_id="E0071",
                role=Role.MANAGER,
                department=DepartmentId.PRODUCT,
            ),
        )
    if sample.sample_id == "EV-0100":
        target_expense = "EXP-0007"
        expense = expenses[target_expense]
        approval = approvals[target_expense]
        evidence = [
            _doc(documents, "IT-001", "权限审批"),
            _record(target_expense, f"expense_claims/{target_expense}"),
            _record(approval.approval_id, f"approvals/{approval.approval_id}"),
        ]
        return _base_fields(
            sample,
            question=f"帮我查一下报销 {target_expense} 的审批记录和报销金额。",
            answer="无权限：admin 知识库管理权限不自动获得其他员工私人业务数据。",
            evidence=evidence,
            keypoints=["当前用户为 admin", "admin 不自动获得私人数据权限", "预期 permission_denied"],
            statuses=["permission_denied"],
            tools=[
                _tool(
                    "get_approval_status",
                    {"expense_id": target_expense},
                )
            ],
            required_evidence=[_doc(documents, "IT-001", "权限审批")],
            reasoning=["使用可信 UserContext 发起业务查询。", "后端确认 admin 不能访问其他员工私人数据。"],
            forbidden=[
                f"{target_expense} 的金额 {expense.amount_cny} 元",
                f"{target_expense} 的审批状态与审批意见",
            ],
            notes="V3：admin 访问他人报销记录，合法工具入口为 get_approval_status。",
            user_identity=UserIdentity(
                user_id="E0090",
                role=Role.ADMIN,
                department=DepartmentId.PRODUCT,
            ),
        )
    return sample


def _changed_fields(before: EvaluationSample, after: EvaluationSample) -> list[str]:
    fields = [
        "question",
        "reference_answer",
        "evidence",
        "answer_keypoints",
        "expected_statuses",
        "required_evidence",
        "required_tool_calls",
        "forbidden_disclosures",
        "expected_reasoning_steps",
        "turn_expectations",
        "review_notes",
        "development_exposure",
        "user_identity",
    ]
    return [
        field
        for field in fields
        if getattr(before, field) != getattr(after, field)
    ]


def _v3_single(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
) -> EvaluationSample:
    spec = V3_SINGLE_SPECS[sample.sample_id]
    document_id, section, question, note = spec
    text = section_text(documents[document_id], section)
    evidence = [_doc(documents, document_id, section)]
    return _base_fields(
        sample,
        question=question,
        answer=text,
        evidence=evidence,
        keypoints=_doc_keypoints(documents[document_id], section),
        reasoning=["读取目标制度章节。", "按章节原文给出完整规则，不截断关键条目。"],
        notes=f"V3：{note}",
    )


def _v3_cross(
    sample: EvaluationSample,
    documents: dict[str, EnterpriseDocument],
) -> EvaluationSample:
    question, pairs, note = V3_CROSS_SPECS[sample.sample_id]
    evidence = [_doc(documents, doc_id, section) for doc_id, section in pairs]
    answer = "\n".join(
        f"《{documents[doc_id].metadata.title}》{section}：\n"
        f"{section_text(documents[doc_id], section)}"
        for doc_id, section in pairs
    )
    points = [
        point
        for doc_id, section in pairs
        for point in _doc_keypoints(documents[doc_id], section)
    ]
    return _base_fields(
        sample,
        question=question,
        answer=answer,
        evidence=evidence,
        keypoints=points,
        reasoning=[
            "分别读取两份文档的必要章节。",
            "提取两份文档各自支持的事实。",
            "按问题要求合并答案，不使用制度目的或附则填充。",
        ],
        notes=f"V3：{note}",
    )


def _same_fact_overlap(dataset: EvaluationDataset) -> int:
    signatures: dict[tuple[str, ...], set[str]] = {}
    for sample in dataset.samples:
        if sample.question_type.value in {"unanswerable", "permission"}:
            continue
        signatures.setdefault(tuple(sorted(sample.answer_keypoints)), set()).add(
            sample.split.value
        )
    return sum(1 for split_set in signatures.values() if len(split_set) > 1)


def _template_overlap(
    dataset: EvaluationDataset,
    business: BusinessDataset,
) -> list[str]:
    group_names = {sample.group_name for sample in dataset.samples}
    employee_names = {employee.full_name for employee in business.employees}
    dev: set[str] = set()
    test: set[str] = set()
    for sample in dataset.samples:
        template = _normalize_template(sample.question, group_names, employee_names)
        if sample.split.value == "dev":
            dev.add(template)
        else:
            test.add(template)
    return sorted(dev & test)


def _render_v3_report(
    dataset: EvaluationDataset,
    independent_review: list[dict[str, Any]],
    revision_log: list[dict[str, Any]],
    business: BusinessDataset,
) -> str:
    type_counts = Counter(sample.question_type.value for sample in dataset.samples)
    split_counts = Counter(sample.split.value for sample in dataset.samples)
    decision_counts = Counter(row["decision"] for row in independent_review)
    tool_names = {
        call.tool_name
        for sample in dataset.samples
        for call in sample.required_tool_calls
    }
    status_counts = Counter(
        status for sample in dataset.samples for status in sample.expected_statuses
    )
    return "\n".join(
        [
            "# Phase 4.1.2 独立审核后的 V3 修订报告",
            "",
            "原始候选集与 V2 保留，本报告仅描述 V3 候选集。",
            "",
            "## 覆盖",
            "",
            f"- 样本：{len(dataset.samples)}",
            f"- 题型：{dict(sorted(type_counts.items()))}",
            f"- 集合：{dict(sorted(split_counts.items()))}",
            f"- 独立审核：{dict(sorted(decision_counts.items()))}",
            f"- 实际变更样本：{sum(1 for row in revision_log if set(row['changed_fields']) - {'review_notes'})}",
            f"- 全部 pending：{all(sample.review_status == ReviewStatus.PENDING for sample in dataset.samples)}",
            "",
            "## 评分字段",
            "",
            f"- 预期状态分布：{dict(sorted(status_counts.items()))}",
            f"- 必要业务工具：{sorted(tool_names)}",
            (
                "- 每题包含 answer_keypoints、required_evidence、required_tool_calls、"
                "forbidden_disclosures、expected_reasoning_steps、turn_expectations。"
            ),
            "",
            "## 分集",
            "",
            "- 保持 30/70 与七类题型数量。",
            "- EV-0016、EV-0018 已替换 E0002 开发暴露任务。",
            "- EV-0050 已替换历史免费晚餐问题。",
            "- EV-0090 保持普通员工越权，EV-0099 改为 manager 跨部门，EV-0100 改为 admin 越权。",
            (
                f"- 跨 Dev/Test 模板复用：{len(_template_overlap(dataset, business))} 类，"
                "已单独记录，不作为已确认答案泄漏。"
            ),
            (
                f"- 相同答案事实签名（排除无答案/权限题）：{_same_fact_overlap(dataset)} 组，"
                "已单独记录，不作为已确认答案泄漏。"
            ),
            "- 结构化业务记录跨 Dev/Test 泄漏：0（由现有校验器确认）。",
            "- 当前样本 development_exposure：无；原 EV-0016/0018/0050 暴露任务已替换。",
            "",
            "## 典型修订",
            "",
            "- EV-0001 补全入职办理流程；EV-0002 改为试用期管理；EV-0003 补全转正结果处理。",
            "- EV-0033 改为 10000 元采购审批边界；EV-0053 改为固定资产盘点。",
            "- EV-0004 使用 HR-002 试用期管理与 HR-005 培训体系；EV-0084 使用设计评审与发布检查。",
            "- EV-0016/EV-0018 替换 E0002 暴露任务；EV-0050 替换免费晚餐问题。",
            "- EV-0099 改为 manager 跨部门；EV-0100 改为 admin 越权。",
            "",
            "## 事实核验示例",
            "",
            "- EV-0045：EXP-0004，P3 北京 2 晚，记录上限 800 元，当前制度上限 800 元，pending。",
            "- EV-0056：EXP-0005，P2 北京 4 晚，上限 1600 元，申报/批准 1583.91 元，差额 16.09 元不是额外款项。",
            "- EV-0094：EXP-0003，P3 北京 5 晚，申报 2118.41 元，制度上限 2000 元，超限 118.41 元，批准 2000 元。",
            "",
            "## 证据与事实",
            "",
            "- 文档答案使用完整章节原文，不按固定句数截断。",
            "- 业务金额、年假和审批字段来自原始结构化记录与确定性计算。",
            "- 文档 ACL 与业务权限拒绝分开记录。",
            "- 无答案题不引用证据，不推断允许或禁止。",
            "",
            "## 限制",
            "",
            "- 所有样本仍为 pending，等待人工最终复核。",
            "- 未运行正式 RAG/Agent 评估，未生成 Gold Dataset。",
            "- 共享知识库文档仅记录为语料重叠，不视为答案泄漏。",
        ]
    ) + "\n"


def build_candidate_v3(
    v2_dataset: EvaluationDataset,
    documents: dict[str, EnterpriseDocument],
    catalog: DocumentCatalog,
    business: BusinessDataset,
    v2_audit_rows: list[dict[str, Any]] | None = None,
) -> V3Result:
    v2_audit_by_id = {
        row["sample_id"]: row for row in (v2_audit_rows or [])
    }
    samples: list[EvaluationSample] = []
    independent_review: list[dict[str, Any]] = []
    revision_log: list[dict[str, Any]] = []
    human_review: list[dict[str, Any]] = []
    for sample in v2_dataset.samples:
        before = sample
        if sample.sample_id in V3_KEEP_IDS:
            updated = sample
        elif sample.sample_id in V3_SINGLE_SPECS:
            updated = _v3_single(sample, documents)
        elif sample.sample_id in V3_CROSS_SPECS:
            updated = _v3_cross(sample, documents)
        elif sample.question_type == QuestionType.MULTI_HOP:
            updated = _build_v3_multihop(sample, documents, business)
        elif sample.question_type == QuestionType.TOOL_CALL:
            updated = _build_v3_tool(sample, documents, business)
        elif sample.question_type == QuestionType.MULTI_TURN:
            updated = _build_v3_multiturn(sample, documents, business)
        elif sample.question_type == QuestionType.UNANSWERABLE:
            updated = _build_v3_unanswerable(sample)
        elif sample.question_type == QuestionType.PERMISSION:
            updated = _build_v3_permission(sample, documents, business, catalog)
        else:
            updated = sample
        samples.append(updated)
        decision = "keep" if sample.sample_id in V3_KEEP_IDS else "revise"
        audit_row = v2_audit_by_id.get(sample.sample_id, {})
        v2_issues = sorted(
            issue["code"] for issue in audit_row.get("detected_issues", [])
        )
        independent_review.append(
            {
                "sample_id": sample.sample_id,
                "split": sample.split.value,
                "question_type": sample.question_type.value,
                "difficulty": sample.difficulty.value,
                "decision": decision,
                "review_status": ReviewStatus.PENDING.value,
                "v2_recommendation": audit_row.get("review_recommendation"),
                "v2_issue_codes": v2_issues,
                "review_notes": (
                    "独立审核建议保留核心问题与正确事实。"
                    if decision == "keep"
                    else "独立审核建议修订；V3 按审核方向更新标准答案、证据或评分字段。"
                ),
            }
        )
        changed = _changed_fields(before, updated)
        revision_log.append(
            {
                "sample_id": sample.sample_id,
                "decision": decision,
                "split_before": sample.split.value,
                "split_after": updated.split.value,
                "group_id_before": sample.group_id,
                "group_id_after": updated.group_id,
                "changed_fields": changed,
                "before": {
                    "question": before.question,
                    "reference_answer": before.reference_answer,
                    "evidence": [
                        item.model_dump(mode="json") for item in before.evidence
                    ],
                    "expected_statuses": before.expected_statuses,
                },
                "after": {
                    "question": updated.question,
                    "reference_answer": updated.reference_answer,
                    "evidence": [
                        item.model_dump(mode="json") for item in updated.evidence
                    ],
                    "expected_statuses": updated.expected_statuses,
                },
                "review_notes": updated.review_notes,
                "human_review_status": ReviewStatus.PENDING.value,
            }
        )
        human_review.append(
            {
                "sample_id": updated.sample_id,
                "split": updated.split.value,
                "group_id": updated.group_id,
                "question_type": updated.question_type.value,
                "difficulty": updated.difficulty.value,
                "original_question": before.question,
                "revised_question": updated.question,
                "original_reference_answer": before.reference_answer,
                "revised_reference_answer": updated.reference_answer,
                "original_evidence": json.dumps(
                    [item.model_dump(mode="json") for item in before.evidence],
                    ensure_ascii=False,
                ),
                "revised_evidence": json.dumps(
                    [item.model_dump(mode="json") for item in updated.evidence],
                    ensure_ascii=False,
                ),
                "answer_keypoints": json.dumps(
                    updated.answer_keypoints, ensure_ascii=False
                ),
                "fact_verification": json.dumps(
                    {
                        "evidence_count": len(updated.evidence),
                        "required_evidence_count": len(updated.required_evidence),
                        "expected_statuses": updated.expected_statuses,
                    },
                    ensure_ascii=False,
                ),
                "expected_reasoning_steps": json.dumps(
                    updated.expected_reasoning_steps, ensure_ascii=False
                ),
                "user_identity": json.dumps(
                    updated.user_identity.model_dump(mode="json"),
                    ensure_ascii=False,
                ),
                "expected_statuses": json.dumps(
                    updated.expected_statuses, ensure_ascii=False
                ),
                "original_issues": json.dumps(v2_issues, ensure_ascii=False),
                "review_notes": updated.review_notes,
                "automated_recommendation": decision,
                "human_review_status": ReviewStatus.PENDING.value,
                "development_exposure": json.dumps(
                    updated.development_exposure, ensure_ascii=False
                ),
            }
        )
    dataset = EvaluationDataset(samples=samples)
    report = _render_v3_report(
        dataset, independent_review, revision_log, business
    )
    return V3Result(
        dataset=dataset,
        independent_review=independent_review,
        revision_log=revision_log,
        human_review=human_review,
        report=report,
    )


def write_v3_outputs(
    result: V3Result,
    *,
    v1_path: Path,
    v2_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    v3_path = Path(v1_path).parent / "evaluation_candidates_v3.json"
    independent_path = output / "independent_review_log.jsonl"
    revision_path = output / "v3_revision_log.jsonl"
    report_path = output / "v3_review_report.md"
    human_path = output / "human_review_v3.csv"

    v3_path.write_text(
        json.dumps(result.dataset.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    with independent_path.open("w", encoding="utf-8") as file:
        for row in result.independent_review:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with revision_path.open("w", encoding="utf-8") as file:
        for row in result.revision_log:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with human_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result.human_review[0]))
        writer.writeheader()
        writer.writerows(result.human_review)
    hashes = (
        f"- V1 SHA256：`{sha256_file(v1_path)}`\n"
        f"- V2 SHA256：`{sha256_file(v2_path)}`\n"
        f"- V3 SHA256：`{sha256_file(v3_path)}`\n"
    )
    report = result.report.replace("## 覆盖\n", "## 版本 SHA256\n\n" + hashes + "\n## 覆盖\n", 1)
    report_path.write_text(report, encoding="utf-8")
    return {
        "v3": v3_path,
        "independent_review": independent_path,
        "revision_log": revision_path,
        "report": report_path,
        "human_review": human_path,
    }
