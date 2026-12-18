"""企业文档目录模型。

目录只描述“要生成什么文档”，不包含具体业务数值。业务数值仍以
`configs/company.yaml` 为唯一事实来源，目录通过 `fact_refs` 引用这些事实。
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import (
    DocumentCategory,
    DocumentId,
    DocumentVersion,
)

FACT_REF_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$"
FactRef = Annotated[str, Field(pattern=FACT_REF_PATTERN)]

DEPARTMENT_PREFIX = {
    DepartmentId.HR: "HR",
    DepartmentId.FINANCE: "FIN",
    DepartmentId.ADMIN: "ADM",
    DepartmentId.IT: "IT",
    DepartmentId.PRODUCT: "PROD",
}

SEED_DOCUMENTS = {
    "HR-001": "1.0",
    "ADM-001": "1.0",
    "FIN-001": "2.0",
}


class FactScope(StrEnum):
    """文档生成时需要注入并校验的事实范围。"""

    COMPANY = "company"
    DEPARTMENTS = "departments"
    CAREER = "career"
    ROLES = "roles"
    POLICIES = "policies"
    TRAVEL = "travel"
    ATTENDANCE = "attendance"


class CatalogDocument(BaseModel):
    """单份规划文档。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: DocumentId
    title: str = Field(min_length=1)
    department: DepartmentId
    category: DocumentCategory
    version: DocumentVersion = "1.0"
    allowed_roles: list[Role] = Field(min_length=1)
    related_documents: list[DocumentId] = Field(default_factory=list)
    seed: bool = False
    topic: str = Field(min_length=1)
    audience: str = Field(min_length=1)
    fact_scopes: list[FactScope] = Field(default_factory=list)
    fact_refs: list[FactRef] = Field(default_factory=list)
    planned_sections: list[str] = Field(min_length=2)
    key_points: list[str] = Field(default_factory=list)

    @field_validator("allowed_roles")
    @classmethod
    def validate_unique_roles(cls, value: list[Role]) -> list[Role]:
        if len(value) != len(set(value)):
            raise ValueError("allowed_roles 不能重复")
        return value

    @field_validator("related_documents")
    @classmethod
    def validate_unique_relations(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("related_documents 不能重复")
        return value

    @field_validator("fact_scopes", "fact_refs")
    @classmethod
    def validate_unique_facts(cls, value: list[Any]) -> list[Any]:
        if len(value) != len(set(value)):
            raise ValueError("fact_scopes 与 fact_refs 不能包含重复项")
        return value

    @field_validator("planned_sections")
    @classmethod
    def validate_sections(cls, value: list[str]) -> list[str]:
        if any(not section.strip() for section in value):
            raise ValueError("planned_sections 不能包含空章节")
        if len(value) != len(set(value)):
            raise ValueError("planned_sections 不能重复")
        return value

    @field_validator("key_points")
    @classmethod
    def validate_key_points(cls, value: list[str]) -> list[str]:
        if any(not point.strip() for point in value):
            raise ValueError("key_points 不能包含空内容")
        return value


class DocumentCatalog(BaseModel):
    """完整文档目录。"""

    model_config = ConfigDict(extra="forbid")

    documents: list[CatalogDocument] = Field(min_length=25, max_length=25)

    @model_validator(mode="after")
    def validate_catalog(self) -> DocumentCatalog:
        ids = [document.document_id for document in self.documents]
        titles = [document.title for document in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("文档编号不能重复")
        if len(titles) != len(set(titles)):
            raise ValueError("文档标题不能重复")

        for department in DepartmentId:
            count = sum(1 for document in self.documents if document.department == department)
            if count != 5:
                raise ValueError(f"部门 {department.value} 必须规划 5 份文档，实际为 {count}")

        for document in self.documents:
            expected_prefix = DEPARTMENT_PREFIX[document.department]
            if not document.document_id.startswith(f"{expected_prefix}-"):
                raise ValueError(
                    f"文档 {document.document_id} 的编号前缀必须为 {expected_prefix}"
                )
            if document.document_id in document.related_documents:
                raise ValueError(f"文档 {document.document_id} 不能关联自身")

        known_ids = set(ids)
        for document in self.documents:
            missing = set(document.related_documents) - known_ids
            if missing:
                raise ValueError(
                    f"文档 {document.document_id} 关联了不存在的文档："
                    f"{'、'.join(sorted(missing))}"
                )

        seed_documents = {
            document.document_id: document.version
            for document in self.documents
            if document.seed
        }
        if seed_documents != SEED_DOCUMENTS:
            raise ValueError(f"种子文档必须且只能为 {SEED_DOCUMENTS}")

        for document in self.documents:
            if not document.seed and document.document_id in SEED_DOCUMENTS:
                raise ValueError(f"种子文档 {document.document_id} 必须标记 seed: true")

        return self

    def get(self, document_id: str) -> CatalogDocument | None:
        """按编号查找目录项。"""

        for document in self.documents:
            if document.document_id == document_id:
                return document
        return None

    @property
    def by_id(self) -> dict[str, CatalogDocument]:
        """返回文档编号到目录项的映射。"""

        return {document.document_id: document for document in self.documents}

    @classmethod
    def from_yaml(cls, path: str | Path) -> DocumentCatalog:
        """从 YAML 文件加载并校验文档目录。"""

        catalog_path = Path(path)
        if not catalog_path.is_file():
            raise FileNotFoundError(f"文档目录文件不存在：{catalog_path}")

        with catalog_path.open("r", encoding="utf-8") as file:
            raw: Any = yaml.safe_load(file)

        if not isinstance(raw, dict):
            raise TypeError(f"文档目录顶层必须是映射结构：{catalog_path}")
        return cls.model_validate(raw)


def load_document_catalog(path: str | Path) -> DocumentCatalog:
    """加载文档目录并返回经过校验的模型对象。"""

    return DocumentCatalog.from_yaml(path)
