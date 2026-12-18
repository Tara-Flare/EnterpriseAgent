"""文档数据质量校验测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from enterpriseagent.data_generation.facts import (
    company_snapshot,
    format_fact,
    resolve_fact,
)
from enterpriseagent.data_generation.quality import (
    CANDIDATE_MARKER,
    load_document_file,
    parse_markdown_document,
    prepare_validation_documents,
    scan_markdown_files,
    validate_corpus,
    validate_document,
)
from enterpriseagent.data_generation.seed import render_document
from enterpriseagent.schemas.catalog import (
    CatalogDocument,
    load_document_catalog,
)
from enterpriseagent.schemas.company import (
    CompanyConfig,
    Role,
    load_company_config,
)
from enterpriseagent.schemas.document import (
    DocumentStatus,
    EnterpriseDocument,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


def build_content(
    entry: CatalogDocument,
    company: CompanyConfig,
    *,
    omit_facts: bool = False,
) -> str:
    snapshot = company_snapshot(company)
    fact_texts: list[str] = []
    if not omit_facts:
        for ref in entry.fact_refs:
            value = resolve_fact(snapshot, ref)
            values = value if isinstance(value, list) else [value]
            fact_texts.extend(format_fact(item) for item in values)

    lines = [f"# {entry.title}", ""]
    for section in entry.planned_sections:
        lines.extend([f"## {section}", ""])
        paragraph = (
            "本制度用于规范相关业务流程，明确员工与管理者的职责边界。"
            "员工应遵守公司规章制度，按照既定流程提交申请并保留必要记录。"
        )
        if fact_texts:
            paragraph += f"本制度执行以下企业标准：{'、'.join(fact_texts)}。"
        lines.extend([paragraph, ""])
        lines.extend(["- 按流程执行", "- 保留记录", ""])
    if entry.seed is False:
        lines.extend([CANDIDATE_MARKER + "。", ""])
    return "\n".join(lines)


def build_document(
    entry: CatalogDocument,
    company: CompanyConfig,
    *,
    status: DocumentStatus | None = None,
    content: str | None = None,
    document_id: str | None = None,
    title: str | None = None,
) -> EnterpriseDocument:
    metadata = {
        "document_id": document_id or entry.document_id,
        "title": title or entry.title,
        "department": entry.department,
        "category": entry.category,
        "version": entry.version,
        "effective_date": company.travel.effective_date,
        "status": status or (
            DocumentStatus.DRAFT if not entry.seed else DocumentStatus.ACTIVE
        ),
        "allowed_roles": list(entry.allowed_roles),
        "related_documents": list(entry.related_documents),
    }
    return EnterpriseDocument.model_validate(
        {
            "metadata": metadata,
            "content": content if content is not None else build_content(entry, company),
        }
    )


@pytest.fixture
def company() -> CompanyConfig:
    return load_company_config(CONFIG_PATH)


@pytest.fixture
def catalog():
    return load_document_catalog(CATALOG_PATH)


def test_existing_seed_documents_pass(catalog, company: CompanyConfig) -> None:
    seed_entries = [entry for entry in catalog.documents if entry.seed]
    documents = [
        load_document_file(
            DOCUMENTS_DIR
            / entry.department.value
            / f"{entry.document_id}_v{entry.version}.md"
        )
        for entry in seed_entries
    ]

    report = validate_corpus(documents, catalog, company)

    assert report.ok
    assert report.checked == len(seed_entries)
    assert {document.metadata.document_id for document in documents} == {
        entry.document_id for entry in seed_entries
    }


def test_formal_knowledge_base_complete(
    catalog,
    company: CompanyConfig,
) -> None:
    expected_paths = {
        entry.document_id: (
            DOCUMENTS_DIR
            / entry.department.value
            / f"{entry.document_id}_v{entry.version}.md"
        )
        for entry in catalog.documents
    }
    for path in expected_paths.values():
        assert path.is_file()

    paths = scan_markdown_files(DOCUMENTS_DIR)
    documents = [load_document_file(path) for path in paths]
    document_ids = {document.metadata.document_id for document in documents}

    assert len(paths) == len(catalog.documents)
    assert len(documents) == len(catalog.documents)
    assert document_ids == set(expected_paths)
    assert all(
        document.metadata.status == DocumentStatus.ACTIVE for document in documents
    )

    report = validate_corpus(documents, catalog, company)

    assert report.ok
    assert report.checked == len(catalog.documents)
    assert report.pending_review == []


def test_valid_candidate_passes(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    document = build_document(entry, company)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert issues == []


def test_metadata_mismatch_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    document = build_document(entry, company, title="错误标题")

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "metadata.title" in {issue.code for issue in issues}


def test_candidate_must_be_draft(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    document = build_document(entry, company, status=DocumentStatus.ACTIVE)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "metadata.status" in {issue.code for issue in issues}


def test_permission_roles_checked(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    document = build_document(entry, company)
    restricted_company = company.model_copy(update={"roles": [Role.EMPLOYEE]})

    issues = validate_document(
        document,
        entry,
        restricted_company,
        is_candidate=True,
    )

    assert "permission.roles" in {issue.code for issue in issues}


def test_missing_fact_value_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    content = build_content(entry, company).replace("3", "4")
    document = build_document(entry, company, content=content)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "fact.value_missing" in {issue.code for issue in issues}


def test_missing_fact_ref_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"].model_copy(
        update={"fact_refs": ["policies.hr.not_exist"]}
    )
    document = build_document(catalog.by_id["HR-002"], company)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "fact.ref_missing" in {issue.code for issue in issues}


def test_placeholder_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    content = build_content(entry, company) + "\n待补充\n"
    document = build_document(entry, company, content=content)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "content.placeholder" in {issue.code for issue in issues}


def test_missing_section_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    content = build_content(entry, company).replace("## 入职准备\n", "")
    document = build_document(entry, company, content=content)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "content.section" in {issue.code for issue in issues}


def test_swapped_accommodation_amounts_report_issue(
    catalog,
    company: CompanyConfig,
) -> None:
    entry = catalog.by_id["FIN-001"]
    document = load_document_file(DOCUMENTS_DIR / "finance" / "FIN-001_v2.0.md")
    changed = document.model_copy(
        update={
            "content": document.content.replace(
                "| 北京 | 400 | 550 | 800 |",
                "| 北京 | 550 | 400 | 800 |",
            )
        }
    )

    issues = validate_document(changed, entry, company, is_candidate=False)

    assert "business.accommodation" in {issue.code for issue in issues}


def test_wrong_accommodation_amount_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["FIN-001"]
    document = load_document_file(DOCUMENTS_DIR / "finance" / "FIN-001_v2.0.md")
    changed = document.model_copy(
        update={
            "content": document.content.replace(
                "| 北京 | 400 | 550 | 800 |",
                "| 北京 | 999 | 550 | 800 |",
            )
        }
    )

    issues = validate_document(changed, entry, company, is_candidate=False)

    assert "business.accommodation" in {issue.code for issue in issues}


def test_wrong_approval_flow_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["ADM-001"]
    document = load_document_file(DOCUMENTS_DIR / "admin" / "ADM-001_v1.0.md")
    changed = document.model_copy(
        update={
            "content": document.content.replace(
                "直属主管 → 部门负责人",
                "直属主管 → 总经理",
            )
        }
    )

    issues = validate_document(changed, entry, company, is_candidate=False)

    assert "business.approval" in {issue.code for issue in issues}


def test_approved_candidate_copy_is_not_duplicate_or_pending(
    catalog,
    company: CompanyConfig,
) -> None:
    formal_entry = catalog.by_id["HR-002"]
    candidate_entry = catalog.by_id["HR-003"]
    formal = build_document(formal_entry, company, status=DocumentStatus.ACTIVE)
    archived_candidate = build_document(
        formal_entry,
        company,
        status=DocumentStatus.DRAFT,
    )
    pending_candidate = build_document(candidate_entry, company)

    documents, candidate_ids = prepare_validation_documents(
        [formal],
        [archived_candidate, pending_candidate],
    )
    report = validate_corpus(
        documents,
        catalog,
        company,
        candidate_ids=candidate_ids,
    )

    assert [doc.metadata.document_id for doc in documents] == ["HR-002", "HR-003"]
    assert candidate_ids == {"HR-003"}
    assert "duplicate.id" not in {issue.code for issue in report.issues}
    assert report.issues == []
    assert report.pending_review == ["HR-003"]


def test_duplicate_content_reports_issue(catalog, company: CompanyConfig) -> None:
    first_entry = catalog.by_id["HR-002"]
    second_entry = catalog.by_id["HR-003"]
    content = build_content(first_entry, company)

    report = validate_corpus(
        [
            build_document(first_entry, company, content=content),
            build_document(second_entry, company, content=content),
        ],
        catalog,
        company,
        candidate_ids={"HR-002", "HR-003"},
    )

    assert "duplicate.content" in {issue.code for issue in report.issues}


def test_duplicate_id_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    first = build_document(entry, company)

    report = validate_corpus(
        [first, first],
        catalog,
        company,
        candidate_ids={"HR-002"},
    )

    assert "duplicate.id" in {issue.code for issue in report.issues}


def test_unknown_catalog_id_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    document = build_document(entry, company, document_id="HR-099")

    report = validate_corpus(
        [document],
        catalog,
        company,
        candidate_ids={"HR-099"},
    )

    assert "metadata.not_in_catalog" in {issue.code for issue in report.issues}


def test_markdown_roundtrip(catalog, company: CompanyConfig) -> None:
    document = load_document_file(DOCUMENTS_DIR / "hr" / "HR-001_v1.0.md")

    parsed = parse_markdown_document(render_document(document))

    assert parsed.metadata.document_id == document.metadata.document_id
    assert parsed.content.strip() == document.content.strip()


def test_template_artifact_reports_issue(catalog, company: CompanyConfig) -> None:
    entry = catalog.by_id["HR-002"]
    content = build_content(entry, company) + "\nrequirement_review_days = 2\n"
    document = build_document(entry, company, content=content)

    issues = validate_document(document, entry, company, is_candidate=True)

    assert "content.template_artifact" in {issue.code for issue in issues}
