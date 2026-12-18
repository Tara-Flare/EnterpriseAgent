"""企业文档批量生成测试。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from enterpriseagent.data_generation.document_generator import generate_documents
from enterpriseagent.data_generation.facts import company_snapshot, format_fact
from enterpriseagent.data_generation.quality import load_document_file
from enterpriseagent.llm.exceptions import LLMAPIError
from enterpriseagent.schemas.company import CompanyConfig, load_company_config
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.schemas.generation import (
    GeneratedDocumentBody,
    GeneratedSectionContent,
)
from enterpriseagent.schemas.llm import TokenUsage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "company.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "document_catalog.yaml"


def collect_fact_texts(company: CompanyConfig) -> list[str]:
    texts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and "_" in value:
            return
        elif not isinstance(value, bool):
            texts.append(format_fact(value))

    walk(company_snapshot(company))
    return texts


class FakeLLMClient:
    """返回可配置正文的假 LLM 客户端。"""

    def __init__(
        self,
        company: CompanyConfig,
        *,
        fail: bool = False,
        omit_facts: bool = False,
    ) -> None:
        self.fact_texts = collect_fact_texts(company)
        self.fail = fail
        self.omit_facts = omit_facts
        self.calls = 0

    def structured_chat(
        self,
        messages: Any,
        response_model: Any,
        **kwargs: Any,
    ) -> Any:
        self.calls += 1
        if self.fail:
            raise LLMAPIError("mock failure", status_code=500)

        prompt = messages[-1].content
        match = re.search(r"共 (\d+) 个", prompt)
        assert match is not None
        section_count = int(match.group(1))

        if self.omit_facts:
            paragraph = "员工应遵守公司规章制度并按照流程办理相关事项。"
        else:
            paragraph = (
                "本制度依据企业模拟业务规则制定，相关标准包括："
                + "、".join(self.fact_texts)
                + "。员工应严格遵守并按规定流程办理。"
            )

        body = GeneratedDocumentBody(
            sections=[
                GeneratedSectionContent(
                    paragraphs=[paragraph],
                    bullets=["按流程执行", "保留必要记录"],
                )
                for _ in range(section_count)
            ]
        )
        return SimpleNamespace(
            data=body,
            usage=TokenUsage(
                prompt_tokens=10,
                completion_tokens=20,
                total_tokens=30,
            ),
        )


@pytest.fixture
def company() -> CompanyConfig:
    return load_company_config(CONFIG_PATH)


def test_generate_two_samples(tmp_path: Path, company: CompanyConfig) -> None:
    output_dir = tmp_path / "candidates"
    client = FakeLLMClient(company)

    result = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=2,
        client=client,
    )

    assert result.counts == {"generated": 2, "skipped": 0, "failed": 0}
    assert result.total_tokens == 60
    assert client.calls == 2
    generated_ids = {item.document_id for item in result.items}
    assert generated_ids == {"HR-002", "HR-003"}

    document = load_document_file(output_dir / "hr" / "HR-002_v1.0.md")
    assert document.metadata.status == DocumentStatus.DRAFT
    assert document.metadata.allowed_roles == [
        role for role in document.metadata.allowed_roles
    ]
    assert document.metadata.effective_date.isoformat() == "2026-01-01"
    assert "待人工审核" in document.content


def test_resume_skips_existing_without_overwrite(
    tmp_path: Path,
    company: CompanyConfig,
) -> None:
    output_dir = tmp_path / "candidates"
    first = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=2,
        client=FakeLLMClient(company),
    )
    first_path = first.items[0].path
    assert first_path is not None
    changed = first_path.read_text(encoding="utf-8") + "\n人工修改\n"
    first_path.write_text(changed, encoding="utf-8")

    client = FakeLLMClient(company)
    second = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=2,
        client=client,
    )

    assert second.counts == {"generated": 0, "skipped": 2, "failed": 0}
    assert client.calls == 0
    assert first_path.read_text(encoding="utf-8") == changed


def test_department_filter(tmp_path: Path, company: CompanyConfig) -> None:
    output_dir = tmp_path / "candidates"

    result = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        department="hr",
        client=FakeLLMClient(company),
    )

    assert result.counts["generated"] == 4
    assert {item.document_id for item in result.items} == {
        "HR-002",
        "HR-003",
        "HR-004",
        "HR-005",
    }


def test_full_generation_creates_22_candidates(
    tmp_path: Path,
    company: CompanyConfig,
) -> None:
    output_dir = tmp_path / "candidates"
    result = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        client=FakeLLMClient(company),
    )

    assert result.counts == {"generated": 22, "skipped": 0, "failed": 0}
    files = sorted(output_dir.rglob("*.md"))
    assert len(files) == 22
    assert not any("HR-001" in path.name for path in files)
    assert not any("ADM-001" in path.name for path in files)
    assert not any("FIN-001" in path.name for path in files)

    resumed = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        client=FakeLLMClient(company),
    )
    assert resumed.counts == {"generated": 0, "skipped": 22, "failed": 0}


def test_quality_failure_is_not_written(
    tmp_path: Path,
    company: CompanyConfig,
) -> None:
    output_dir = tmp_path / "candidates"

    result = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=1,
        client=FakeLLMClient(company, omit_facts=True),
    )

    assert result.counts == {"generated": 0, "skipped": 0, "failed": 1}
    assert not (output_dir / "hr" / "HR-002_v1.0.md").exists()
    assert result.failures[0].error is not None
    assert "质量校验未通过" in result.failures[0].error


def test_llm_failure_is_reported(tmp_path: Path, company: CompanyConfig) -> None:
    output_dir = tmp_path / "candidates"

    result = generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=1,
        client=FakeLLMClient(company, fail=True),
    )

    assert result.counts == {"generated": 0, "skipped": 0, "failed": 1}
    assert result.failures[0].error == "mock failure"
    assert not (output_dir / "hr" / "HR-002_v1.0.md").exists()


def test_generation_report_is_written(tmp_path: Path, company: CompanyConfig) -> None:
    output_dir = tmp_path / "candidates"
    report_path = tmp_path / "report.json"

    generate_documents(
        CONFIG_PATH,
        CATALOG_PATH,
        output_dir,
        limit=1,
        client=FakeLLMClient(company),
        report_path=report_path,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["counts"] == {"generated": 1, "skipped": 0, "failed": 0}
    assert report["tokens"]["total_tokens"] == 30
    assert report["items"][0]["document_id"] == "HR-002"


def test_invalid_limit_rejected(tmp_path: Path, company: CompanyConfig) -> None:
    with pytest.raises(ValueError, match="limit"):
        generate_documents(
            CONFIG_PATH,
            CATALOG_PATH,
            tmp_path / "candidates",
            limit=0,
            client=FakeLLMClient(company),
        )
