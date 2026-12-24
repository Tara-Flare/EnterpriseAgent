"""企业文档 Schema 测试。"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import (
    DocumentCategory,
    DocumentMetadata,
    DocumentStatus,
    EnterpriseDocument,
)


def make_metadata(**overrides: Any) -> DocumentMetadata:
    data: dict[str, Any] = {
        "document_id": "HR-001",
        "title": "员工职级管理制度",
        "department": "hr",
        "category": "policy",
        "version": "1.0",
        "effective_date": date(2026, 1, 1),
        "status": "active",
        "allowed_roles": ["employee", "manager", "admin"],
        "related_documents": ["FIN-001"],
    }
    data.update(overrides)
    return DocumentMetadata(**data)


def make_document(**overrides: Any) -> EnterpriseDocument:
    data: dict[str, Any] = {
        "metadata": make_metadata(),
        "content": "# 员工职级管理制度\n\n正文内容。",
    }
    data.update(overrides)
    return EnterpriseDocument(**data)


def test_valid_document_can_be_created() -> None:
    document = make_document()

    assert document.metadata.department is DepartmentId.HR
    assert document.metadata.category is DocumentCategory.POLICY
    assert document.metadata.status is DocumentStatus.ACTIVE
    assert Role.EMPLOYEE in document.metadata.allowed_roles


@pytest.mark.parametrize("field, value", [("department", "legal")])
def test_invalid_department_fails(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        make_metadata(**{field: value})


def test_invalid_role_fails() -> None:
    with pytest.raises(ValidationError):
        make_metadata(allowed_roles=["employee", "guest"])


def test_invalid_status_fails() -> None:
    with pytest.raises(ValidationError):
        make_metadata(status="archived")


def test_invalid_effective_date_fails() -> None:
    with pytest.raises(ValidationError):
        make_metadata(effective_date="2026-13-01")


def test_blank_content_fails() -> None:
    with pytest.raises(ValidationError, match="文档正文"):
        make_document(content="   \n\t  ")


def test_missing_allowed_roles_fails() -> None:
    with pytest.raises(ValidationError):
        make_metadata(allowed_roles=None)


@pytest.mark.parametrize(
    "field, value",
    [
        ("document_id", "../HR-001"),
        ("document_id", "HR/001"),
        ("document_id", "HR-001\n"),
        ("version", "../1.0"),
        ("version", "1.0/../2.0"),
        ("version", "1.0\n"),
    ],
)
def test_unsafe_identifier_rejected(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        make_metadata(**{field: value})


def test_json_serialization() -> None:
    payload = make_document().model_dump(mode="json")
    encoded = json.dumps(payload, ensure_ascii=False)

    assert payload["metadata"]["effective_date"] == "2026-01-01"
    assert payload["metadata"]["department"] == "hr"
    assert payload["metadata"]["allowed_roles"] == ["employee", "manager", "admin"]
    assert "员工职级管理制度" in encoded


def test_unknown_field_fails() -> None:
    with pytest.raises(ValidationError):
        make_metadata(unexpected_field="not allowed")
