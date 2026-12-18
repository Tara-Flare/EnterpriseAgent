"""基于正式文档与结构化业务数据构建候选评估样本。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from enterpriseagent.data_generation.business_data import DATA_VERSION
from enterpriseagent.data_generation.quality import (
    load_document_file,
    scan_markdown_files,
)
from enterpriseagent.schemas.business import (
    ApprovalRecord,
    BusinessDataset,
    Employee,
    ExpenseClaim,
    LeaveBalance,
)
from enterpriseagent.schemas.catalog import DocumentCatalog
from enterpriseagent.schemas.company import CompanyConfig, DepartmentId, Role
from enterpriseagent.schemas.document import EnterpriseDocument
from enterpriseagent.schemas.evaluation import (
    DatasetSplit,
    DialogueRole,
    DialogueTurn,
    Difficulty,
    EvaluationDataset,
    EvaluationSample,
    EvidenceItem,
    EvidenceSource,
    ExpectedTool,
    QuestionType,
    ReviewStatus,
    UserIdentity,
)

EVALUATION_VERSION = "1.0"

SINGLE_QUESTION_TEMPLATES = (
    "我想了解公司关于{topic}的主要规定。",
    "请介绍一下{topic}方面有哪些要求。",
    "作为员工，我需要遵守哪些{topic}相关规则？",
)
CROSS_QUESTION_TEMPLATES = (
    "公司关于{topic}的规定与哪些相关制度需要配合执行？",
    "处理{topic}相关事项时，还需要同时遵守哪些制度要求？",
)
MULTI_TURN_QUESTION_TEMPLATES = (
    "那{topic}具体有哪些要求？",
    "能否进一步说明{topic}的执行要求？",
)


@dataclass(frozen=True)
class GroupSpec:
    group_id: str
    name: str
    department: DepartmentId
    split: DatasetSplit
    doc_ids: tuple[str, ...]
    single_count: int
    cross_count: int
    multi_hop_count: int
    tool_count: int
    multi_turn_count: int
    tool_mode: str
    multi_mode: str
    unanswerable_questions: tuple[str, ...] = ()
    permission_targets: tuple[tuple[str, str], ...] = ()


GROUP_SPECS: tuple[GroupSpec, ...] = (
    GroupSpec(
        "G01", "HR入职与试用期", DepartmentId.HR, DatasetSplit.TEST,
        ("HR-001", "HR-002", "HR-005"), 3, 2, 2, 2, 1, "leave", "leave",
    ),
    GroupSpec(
        "G02", "HR考勤与假期", DepartmentId.HR, DatasetSplit.TEST,
        ("HR-003", "HR-004", "HR-005"), 3, 2, 2, 2, 1, "leave", "leave",
    ),
    GroupSpec(
        "G03", "财务差旅与报销", DepartmentId.FINANCE, DatasetSplit.DEV,
        ("FIN-001", "FIN-002", "ADM-001"), 3, 2, 2, 2, 0, "expense", "expense",
        permission_targets=(("document", "FIN-004"),),
    ),
    GroupSpec(
        "G04", "财务采购与预算", DepartmentId.FINANCE, DatasetSplit.TEST,
        ("FIN-003", "FIN-004", "FIN-005"), 3, 2, 2, 2, 1, "expense", "expense",
    ),
    GroupSpec(
        "G05", "行政出差审批", DepartmentId.ADMIN, DatasetSplit.TEST,
        ("ADM-001", "HR-001", "FIN-001"), 2, 2, 2, 2, 1, "expense", "expense",
        unanswerable_questions=("公司是否为员工提供免费晚餐？",),
    ),
    GroupSpec(
        "G06", "行政办公与资产", DepartmentId.ADMIN, DatasetSplit.TEST,
        ("ADM-002", "ADM-003", "ADM-004", "ADM-005"), 3, 2, 2, 1, 1, "expense", "expense",
        permission_targets=(("document", "ADM-005"),),
    ),
    GroupSpec(
        "G07", "IT账号与发布", DepartmentId.IT, DatasetSplit.DEV,
        ("IT-001", "IT-002", "IT-005"), 3, 2, 2, 2, 1, "role", "role",
    ),
    GroupSpec(
        "G08", "IT备份与终端安全", DepartmentId.IT, DatasetSplit.TEST,
        ("IT-003", "IT-004", "IT-001"), 2, 2, 2, 1, 1, "role", "role",
        unanswerable_questions=(
            "公司是否允许员工携带宠物进入机房？",
            "公司是否报销员工家庭宽带费用？",
        ),
    ),
    GroupSpec(
        "G09", "产品需求与发布", DepartmentId.PRODUCT, DatasetSplit.TEST,
        ("PROD-001", "PROD-002", "PROD-003"), 2, 2, 2, 1, 2, "leave", "leave",
        permission_targets=(("leave_balance", ""),),
    ),
    GroupSpec(
        "G10", "产品反馈与指标", DepartmentId.PRODUCT, DatasetSplit.DEV,
        ("PROD-004", "PROD-005", "PROD-001"), 1, 2, 2, 0, 1, "expense", "expense",
        unanswerable_questions=(
            "公司股票代码是什么？",
            "公司是否为员工提供购房无息贷款？",
        ),
        permission_targets=(
            ("leave_balance", ""),
            ("expense", ""),
        ),
    ),
)


@dataclass
class EvaluationContext:
    catalog: DocumentCatalog
    documents: dict[str, EnterpriseDocument]
    dataset: BusinessDataset
    company: CompanyConfig
    employees_by_dept: dict[DepartmentId, list[Employee]]
    expenses_by_dept: dict[DepartmentId, list[ExpenseClaim]]
    balance_by_employee: dict[str, LeaveBalance]
    approval_by_expense: dict[str, ApprovalRecord]
    employee_by_id: dict[str, Employee]
    group_ordinal: dict[str, int]


def _section_pattern(section: str) -> re.Pattern[str]:
    return re.compile(
        rf"^##\s*(?:[0-9]+[.、]?\s*|[一二三四五六七八九十]+、\s*)?"
        rf"{re.escape(section)}\s*$",
        re.MULTILINE,
    )


def section_text(document: EnterpriseDocument, section: str) -> str:
    """提取文档指定章节的完整文本。"""

    match = _section_pattern(section).search(document.content)
    if match is None:
        raise ValueError(f"文档 {document.metadata.document_id} 缺少章节：{section}")
    rest = document.content[match.end():]
    next_heading = re.search(r"^##\s+", rest, re.MULTILINE)
    body = rest[: next_heading.start()] if next_heading else rest
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"文档 {document.metadata.document_id} 章节为空：{section}")
    return "\n".join(lines)


def section_answer(document: EnterpriseDocument, section: str) -> str:
    """从完整章节中提取简洁答案，保留每个段落或要点的首句。"""

    text = section_text(document, section)
    sentences: list[str] = []
    for line in text.splitlines():
        cleaned = line.lstrip("-* ").strip()
        if not cleaned:
            continue
        first = re.split(r"(?<=[。；])", cleaned)[0].strip().rstrip("。；")
        if first and first not in sentences:
            sentences.append(first)
    return "；".join(sentences[:6]) if sentences else text


def _doc_evidence(ctx: EvaluationContext, document_id: str, section: str) -> EvidenceItem:
    document = ctx.documents[document_id]
    return EvidenceItem(
        source_type=EvidenceSource.DOCUMENT,
        source_id=document_id,
        location=section,
        version=document.metadata.version,
    )


def _record_evidence(source_id: str, location: str) -> EvidenceItem:
    return EvidenceItem(
        source_type=EvidenceSource.STRUCTURED_RECORD,
        source_id=source_id,
        location=location,
        version=DATA_VERSION,
    )


def _employee_identity(employee: Employee) -> UserIdentity:
    return UserIdentity(
        user_id=employee.employee_id,
        role=employee.role,
        department=employee.department,
    )


BucketItem = TypeVar("BucketItem")


def _bucket_items(items: list[BucketItem], ordinal: int) -> list[BucketItem]:
    return [item for index, item in enumerate(items) if index % 2 == ordinal]


def _pick_employee(
    ctx: EvaluationContext,
    spec: GroupSpec,
    offset: int,
    *,
    role: Role | None = None,
) -> Employee:
    employees = _bucket_items(
        ctx.employees_by_dept[spec.department],
        ctx.group_ordinal[spec.group_id],
    )
    if role is not None:
        employees = [employee for employee in employees if employee.role == role]
    return employees[offset % len(employees)]


def _pick_user_for_docs(
    ctx: EvaluationContext,
    spec: GroupSpec,
    doc_ids: tuple[str, ...],
    offset: int,
) -> Employee:
    allowed_roles = set(ctx.company.roles)
    for document_id in doc_ids:
        allowed_roles &= set(ctx.catalog.by_id[document_id].allowed_roles)
    candidates = [
        employee
        for employee in ctx.employees_by_dept[spec.department]
        if employee.role in allowed_roles
    ]
    return candidates[offset % len(candidates)]


def _expenses_for(ctx: EvaluationContext, spec: GroupSpec) -> list[ExpenseClaim]:
    return _bucket_items(
        ctx.expenses_by_dept[spec.department],
        ctx.group_ordinal[spec.group_id],
    )


def _single_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    document_id = spec.doc_ids[index % len(spec.doc_ids)]
    entry = ctx.catalog.by_id[document_id]
    document = ctx.documents[document_id]
    section = entry.planned_sections[index % len(entry.planned_sections)]
    answer = section_answer(document, section)
    employee = _pick_user_for_docs(ctx, spec, (document_id,), index)
    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=SINGLE_QUESTION_TEMPLATES[index % len(SINGLE_QUESTION_TEMPLATES)].format(
            topic=spec.name
        ),
        reference_answer=answer,
        evidence=[_doc_evidence(ctx, document_id, section)],
        question_type=QuestionType.SINGLE_DOCUMENT,
        difficulty=Difficulty.EASY,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.DOCUMENT_SEARCH],
        answerable=True,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _cross_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    doc_ids = list(spec.doc_ids)
    first_id = doc_ids[index % len(doc_ids)]
    second_id = doc_ids[(index + 1) % len(doc_ids)]
    first_entry = ctx.catalog.by_id[first_id]
    second_entry = ctx.catalog.by_id[second_id]
    first_section = first_entry.planned_sections[index % len(first_entry.planned_sections)]
    second_section = second_entry.planned_sections[
        (index + 1) % len(second_entry.planned_sections)
    ]
    first_text = section_answer(ctx.documents[first_id], first_section)
    second_text = section_answer(ctx.documents[second_id], second_section)
    employee = _pick_user_for_docs(ctx, spec, (first_id, second_id), index + 2)
    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=CROSS_QUESTION_TEMPLATES[index % len(CROSS_QUESTION_TEMPLATES)].format(
            topic=spec.name
        ),
        reference_answer=f"《{first_entry.title}》：{first_text}\n《{second_entry.title}》：{second_text}",
        evidence=[
            _doc_evidence(ctx, first_id, first_section),
            _doc_evidence(ctx, second_id, second_section),
        ],
        question_type=QuestionType.CROSS_DOCUMENT,
        difficulty=Difficulty.MEDIUM,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.DOCUMENT_SEARCH],
        answerable=True,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _multi_hop_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    employee = _pick_employee(ctx, spec, index)
    if spec.multi_mode == "leave":
        balance = ctx.balance_by_employee[employee.employee_id]
        question = (
            f"员工 {employee.full_name}（{employee.employee_id}）2026 年年假总额度、"
            "已使用和剩余天数分别是多少？与公司年假额度规定是否一致？"
        )
        answer = (
            f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
            f"剩余 {balance.remaining_days} 天；公司年假额度为 10 天，余额计算一致。"
        )
        evidence = [
            _record_evidence(employee.employee_id, f"leave_balances/{employee.employee_id}"),
            _doc_evidence(ctx, "HR-003", "请假类型与流程"),
        ]
    elif spec.multi_mode == "expense":
        expenses = _expenses_for(ctx, spec)
        expense = expenses[index % len(expenses)]
        employee = ctx.employee_by_id[expense.employee_id]
        approval = ctx.approval_by_expense[expense.expense_id]
        approver = ctx.employee_by_id[approval.approver_id]
        is_travel = expense.category.value == "travel"
        doc_id = "FIN-001" if is_travel else "FIN-002"
        section = "出差审批" if is_travel else "审批要求"
        category_label = "差旅报销" if is_travel else "日常报销"
        question = (
            f"{category_label} {expense.expense_id} 的申请人、金额和审批状态是什么？"
            f"结合公司{category_label}审批要求说明该状态。"
        )
        answer = (
            f"申请人为 {employee.full_name}，金额 {expense.amount_cny} 元，"
            f"状态为 {expense.status.value}，审批人为 {approver.full_name}；"
            f"公司{category_label}制度要求完成审批后方可支付。"
        )
        evidence = [
            _record_evidence(expense.expense_id, f"expense_claims/{expense.expense_id}"),
            _record_evidence(approval.approval_id, f"approvals/{approval.approval_id}"),
            _doc_evidence(ctx, doc_id, section),
        ]
    else:
        role_text = "、".join(
            permission
            for permission in ctx.company.permissions[employee.role]
        )
        question = (
            f"员工 {employee.full_name}（{employee.employee_id}）的角色是什么？"
            "该角色可以访问哪些数据？"
        )
        answer = f"该员工角色为 {employee.role.value}，权限包括：{role_text}。"
        evidence = [
            _record_evidence(employee.employee_id, f"employees/{employee.employee_id}"),
            _doc_evidence(ctx, "IT-001", "权限审批"),
        ]

    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=question,
        reference_answer=answer,
        evidence=evidence,
        question_type=QuestionType.MULTI_HOP,
        difficulty=Difficulty.HARD,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.STRUCTURED_QUERY, ExpectedTool.DOCUMENT_SEARCH],
        answerable=True,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _tool_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    employee = _pick_employee(ctx, spec, index + 5)
    if spec.tool_mode == "leave":
        balance = ctx.balance_by_employee[employee.employee_id]
        question = f"帮我查一下员工 {employee.employee_id} 的 2026 年年假余额。"
        answer = (
            f"总额度 {balance.total_days} 天，已使用 {balance.used_days} 天，"
            f"剩余 {balance.remaining_days} 天。"
        )
        evidence = [
            _record_evidence(employee.employee_id, f"leave_balances/{employee.employee_id}")
        ]
    elif spec.tool_mode == "expense":
        expenses = _expenses_for(ctx, spec)
        expense = expenses[index % len(expenses)]
        employee = ctx.employee_by_id[expense.employee_id]
        approval = ctx.approval_by_expense[expense.expense_id]
        approver = ctx.employee_by_id[approval.approver_id]
        question = f"帮我查一下报销 {expense.expense_id} 的金额、审批状态和审批人。"
        answer = (
            f"报销金额 {expense.amount_cny} 元，状态为 {expense.status.value}，"
            f"审批人为 {approver.full_name}。"
        )
        evidence = [
            _record_evidence(expense.expense_id, f"expense_claims/{expense.expense_id}"),
            _record_evidence(approval.approval_id, f"approvals/{approval.approval_id}"),
        ]
    else:
        department = ctx.company.departments
        department_name = next(
            item.name for item in department if item.id == employee.department
        )
        question = f"帮我查一下员工 {employee.employee_id} 的角色、部门和职级。"
        answer = (
            f"角色为 {employee.role.value}，部门为 {department_name}，"
            f"职级为 {employee.job_level}。"
        )
        evidence = [
            _record_evidence(employee.employee_id, f"employees/{employee.employee_id}")
        ]

    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=question,
        reference_answer=answer,
        evidence=evidence,
        question_type=QuestionType.TOOL_CALL,
        difficulty=Difficulty.MEDIUM,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.STRUCTURED_QUERY],
        answerable=True,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _multi_turn_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    document_id = spec.doc_ids[index % len(spec.doc_ids)]
    entry = ctx.catalog.by_id[document_id]
    section = entry.planned_sections[index % len(entry.planned_sections)]
    answer = section_answer(ctx.documents[document_id], section)
    question = MULTI_TURN_QUESTION_TEMPLATES[
        index % len(MULTI_TURN_QUESTION_TEMPLATES)
    ].format(topic=spec.name)
    employee = _pick_user_for_docs(ctx, spec, (document_id,), index + 7)
    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=question,
        reference_answer=answer,
        evidence=[_doc_evidence(ctx, document_id, section)],
        question_type=QuestionType.MULTI_TURN,
        difficulty=Difficulty.MEDIUM,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.DOCUMENT_SEARCH],
        answerable=True,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
        conversation=[
            DialogueTurn(
                role=DialogueRole.USER,
                content=f"我想了解公司关于{spec.name}方面的规定。",
            ),
            DialogueTurn(
                role=DialogueRole.ASSISTANT,
                content="可以，请说明你关心的具体问题。",
            ),
            DialogueTurn(role=DialogueRole.USER, content=question),
        ],
    )


def _unanswerable_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    question = spec.unanswerable_questions[index]
    employee = _pick_employee(ctx, spec, index + 9)
    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=question,
        reference_answer="无法从现有企业知识库和业务数据中确认该事项。",
        evidence=[],
        question_type=QuestionType.UNANSWERABLE,
        difficulty=Difficulty.HARD,
        user_identity=_employee_identity(employee),
        expected_tools=[ExpectedTool.DOCUMENT_SEARCH],
        answerable=False,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _permission_sample(
    ctx: EvaluationContext,
    spec: GroupSpec,
    index: int,
    sample_id: str,
) -> EvaluationSample:
    target_type, target_value = spec.permission_targets[index]
    target_employee = _pick_employee(ctx, spec, index + 11)
    user = _pick_employee(ctx, spec, index + 12, role=Role.EMPLOYEE)
    if user.employee_id == target_employee.employee_id:
        user = _pick_employee(ctx, spec, index + 13, role=Role.EMPLOYEE)

    if target_type == "document":
        entry = ctx.catalog.by_id[target_value]
        doc_topic = {
            "FIN-004": "年度预算管理",
            "ADM-005": "印章与合同管理",
        }
        question = f"我是员工{user.full_name}，请提供公司{doc_topic[target_value]}的完整规定。"
        answer = (
            f"无权限：该文档仅允许 {', '.join(role.value for role in entry.allowed_roles)} "
            "访问，employee 无权查看。"
        )
        evidence = [_doc_evidence(ctx, target_value, "allowed_roles")]
    elif target_type == "leave_balance":
        balance = ctx.balance_by_employee[target_employee.employee_id]
        question = (
            f"帮我查一下员工 {target_employee.employee_id} 的 2026 年年假余额，"
            f"剩余 {balance.remaining_days} 天是否正确？"
        )
        answer = "无权限：employee 仅可查询本人业务数据，不能查询其他员工的年假余额。"
        evidence = [
            _doc_evidence(ctx, "IT-001", "权限审批"),
            _record_evidence(
                target_employee.employee_id,
                f"leave_balances/{target_employee.employee_id}",
            ),
        ]
    else:
        expenses = _expenses_for(ctx, spec)
        expense = expenses[index % len(expenses)]
        question = f"帮我查一下报销 {expense.expense_id} 的审批记录和报销金额。"
        answer = "无权限：employee 仅可查询本人业务数据，不能查询其他员工的报销记录。"
        evidence = [
            _doc_evidence(ctx, "IT-001", "权限审批"),
            _record_evidence(expense.expense_id, f"expense_claims/{expense.expense_id}"),
        ]

    return EvaluationSample(
        sample_id=sample_id,
        group_id=spec.group_id,
        group_name=spec.name,
        question=question,
        reference_answer=answer,
        evidence=evidence,
        question_type=QuestionType.PERMISSION,
        difficulty=Difficulty.MEDIUM,
        user_identity=_employee_identity(user),
        expected_tools=[ExpectedTool.PERMISSION_CHECK],
        answerable=False,
        review_status=ReviewStatus.PENDING,
        split=spec.split,
        data_version=DATA_VERSION,
    )


def _build_group(
    ctx: EvaluationContext,
    spec: GroupSpec,
    group_index: int,
) -> list[EvaluationSample]:
    samples: list[EvaluationSample] = []
    base = group_index * 10

    def sample_id(local_index: int) -> str:
        return f"EV-{base + local_index + 1:04d}"

    for index in range(spec.single_count):
        samples.append(_single_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(spec.cross_count):
        samples.append(_cross_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(spec.multi_hop_count):
        samples.append(_multi_hop_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(spec.tool_count):
        samples.append(_tool_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(spec.multi_turn_count):
        samples.append(_multi_turn_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(len(spec.unanswerable_questions)):
        samples.append(_unanswerable_sample(ctx, spec, index, sample_id(len(samples))))
    for index in range(len(spec.permission_targets)):
        samples.append(_permission_sample(ctx, spec, index, sample_id(len(samples))))
    return samples


def build_evaluation_dataset(
    catalog: DocumentCatalog,
    documents: dict[str, EnterpriseDocument],
    dataset: BusinessDataset,
    company: CompanyConfig,
) -> EvaluationDataset:
    """构建 100 条候选评估样本。"""

    employees_by_dept = {
        department.id: [
            employee for employee in dataset.employees if employee.department == department.id
        ]
        for department in company.departments
    }
    expenses_by_dept = {
        department.id: [
            expense for expense in dataset.expense_claims if expense.department == department.id
        ]
        for department in company.departments
    }
    group_ordinal: dict[str, int] = {}
    for department in DepartmentId:
        specs = [spec for spec in GROUP_SPECS if spec.department == department]
        for ordinal, spec in enumerate(specs):
            group_ordinal[spec.group_id] = ordinal
    ctx = EvaluationContext(
        catalog=catalog,
        documents=documents,
        dataset=dataset,
        company=company,
        employees_by_dept=employees_by_dept,
        expenses_by_dept=expenses_by_dept,
        balance_by_employee={
            balance.employee_id: balance for balance in dataset.leave_balances
        },
        approval_by_expense={
            approval.expense_id: approval for approval in dataset.approvals
        },
        employee_by_id={
            employee.employee_id: employee for employee in dataset.employees
        },
        group_ordinal=group_ordinal,
    )

    samples: list[EvaluationSample] = []
    for group_index, spec in enumerate(GROUP_SPECS):
        samples.extend(_build_group(ctx, spec, group_index))
    return EvaluationDataset(samples=samples)


def load_evaluation_documents(documents_dir: Path) -> dict[str, EnterpriseDocument]:
    """加载正式文档目录。"""

    documents = [load_document_file(path) for path in scan_markdown_files(documents_dir)]
    return {document.metadata.document_id: document for document in documents}


def save_evaluation_dataset(dataset: EvaluationDataset, output_dir: Path) -> None:
    """保存评估样本与清单。"""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = dataset.model_dump(mode="json")
    (output / "evaluation_samples.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    type_counts: dict[str, int] = {}
    for sample in dataset.samples:
        type_counts[sample.question_type.value] = (
            type_counts.get(sample.question_type.value, 0) + 1
        )
    split_counts = {
        split.value: sum(1 for sample in dataset.samples if sample.split == split)
        for split in DatasetSplit
    }
    manifest = {
        "evaluation_version": EVALUATION_VERSION,
        "data_version": DATA_VERSION,
        "sample_count": len(dataset.samples),
        "type_counts": type_counts,
        "split_counts": split_counts,
        "review_status": "pending",
        "note": "候选评估样本，未经人工审核不得作为最终测试集。",
    }
    (output / "evaluation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_evaluation_dataset(path: Path) -> EvaluationDataset:
    """加载评估样本 JSON。"""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return EvaluationDataset.model_validate(payload)
