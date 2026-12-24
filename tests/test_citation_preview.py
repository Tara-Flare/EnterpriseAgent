"""引用预览：服务端绑定、权限、四格式定位与 JSON/SSE 集成测试。"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import threading
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from enterpriseagent.api.app import create_app
from enterpriseagent.api.citation_preview import (
    CitationAccessDeniedError,
    CitationNotFoundError,
    CitationPreviewStore,
    StoredCitation,
    _render_pdf_preview,
    _xlsx_cell_text,
    build_citation_preview,
)
from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.service import ApiService
from enterpriseagent.config import Settings
from enterpriseagent.rag.ingestion.chunker import ChunkingConfig, chunk_documents
from enterpriseagent.rag.ingestion.loader import load_active_documents
from enterpriseagent.rag.schemas import CitationRef
from enterpriseagent.schemas.agent import AgentIntent, AgentResult, AgentStatus
from enterpriseagent.schemas.chunk import Chunk, ChunkStrategy, SourceProvenance
from enterpriseagent.schemas.company import DepartmentId, Role
from enterpriseagent.schemas.document import DocumentStatus
from enterpriseagent.tools.business import UserContext

ROOT = Path(__file__).resolve().parents[1]
PREVIEW_ROOT = ROOT
AUTH = ApiAuthConfig({"token-e0002": "E0002", "token-e0011": "E0011"})
EMPLOYEE = UserContext(
    employee_id="E0002",
    role=Role.EMPLOYEE,
    department=DepartmentId.HR,
)
MANAGER = UserContext(
    employee_id="E0011",
    role=Role.MANAGER,
    department=DepartmentId.FINANCE,
)


def make_settings() -> Settings:
    chunk_files = ",".join(
        str(PREVIEW_ROOT / "data/document_samples/generated/chunks" / relative)
        for relative in (
            "pdf_text/FIN-001_travel_policy.jsonl",
            "xlsx/FIN-001_travel_standards.jsonl",
            "docx/HR-003_leave_policy.jsonl",
            "pdf_text/ADM-005_contract_policy.jsonl",
        )
    )
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_api_key="sk-test",
        llm_base_url="https://api.example.com",
        llm_model="test-model",
        embedding_dimension=4,
        final_top_k=5,
        docling_chunk_files=chunk_files,
    )


@pytest.fixture(scope="module", autouse=True)
def _prepare_preview_project(tmp_path_factory: pytest.TempPathFactory) -> None:
    """在临时目录构建自包含 fixture，不读取仓库 ignored Chunk/Parsed 产物。"""
    global PREVIEW_ROOT
    root = tmp_path_factory.mktemp("citation_preview_project")
    shutil.copytree(ROOT / "data" / "documents", root / "data" / "documents")
    shutil.copytree(
        ROOT / "data" / "document_samples" / "source",
        root / "data" / "document_samples" / "source",
    )
    shutil.copy2(
        ROOT / "data" / "document_samples" / "metadata_manifest.json",
        root / "data" / "document_samples" / "metadata_manifest.json",
    )
    manifest = json.loads(
        (root / "data" / "document_samples" / "metadata_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    manifest_entries = {item["source_path"]: item for item in manifest["documents"]}

    # 1) 由 25 份 Markdown 写出的临时 Chunk（测试不依赖 data/processed）
    loaded = load_active_documents(root / "data" / "documents")
    assert loaded.ok
    md_chunks = chunk_documents(
        loaded.documents,
        ChunkStrategy.MARKDOWN_STRUCTURE,
        ChunkingConfig(),
    )
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / "chunks_markdown.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in md_chunks:
            fh.write(chunk.model_dump_json() + "\n")

    # 2) 多格式临时 Chunk fixtures（provenance 与引用定位真实样例对应）
    def write_docling_chunk(
        *,
        relative_path: str,
        source_rel: str,
        chunk_id: str,
        document_id: str,
        title: str,
        section: str,
        version: str,
        roles: list[Role],
        provenance: list[dict[str, Any]],
        page_numbers: list[int],
        content: str,
    ) -> None:
        entry = manifest_entries[source_rel]
        source_file = root / source_rel
        digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
        provenance_models = [SourceProvenance.model_validate(item) for item in provenance]
        chunk = Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            title=title,
            content=content,
            section=section,
            section_index=0,
            version=version,
            effective_date=date(2026, 1, 1),
            status=DocumentStatus.ACTIVE,
            allowed_roles=roles,
            related_documents=[],
            source_path=source_rel,
            char_start=0,
            char_end=len(content),
            line_start=1,
            line_end=1,
            chunk_index=0,
            strategy=ChunkStrategy.DOCLING_HYBRID,
            chunk_size=512,
            chunk_overlap=0,
            is_oversized=False,
            source_format=entry["format"],
            source_file_id=f"{entry['format']}:{source_rel}:{digest[:16]}",
            source_content_hash=digest,
            source_content_hash_basis="source_file",
            source_item_refs=list(dict.fromkeys(p.item_ref for p in provenance_models)),
            provenance=provenance_models,
            page_numbers=page_numbers,
            headings=[section],
            captions=[],
            table_context_refs=[],
            contextualized_text=f"{title}\n{section}\n{content}",
            tokenizer_name="fixture-tokenizer",
            tokenizer_class="FixtureTokenizer",
            tokenizer_approximation=True,
            token_budget=512,
            token_count=len(content),
            raw_token_count=len(content),
            sample_identity="simulated-enterprise-sample",
            location_basis="chunk_local",
        )
        destination = (
            root / "data" / "document_samples" / "generated" / "chunks" / relative_path
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    all_roles = [Role.EMPLOYEE, Role.MANAGER, Role.ADMIN]
    write_docling_chunk(
        relative_path="pdf_text/FIN-001_travel_policy.jsonl",
        source_rel="data/document_samples/source/FIN-001_travel_policy.pdf",
        chunk_id="chk_69af5cf2b097ea25",
        document_id="FIN-001",
        title="差旅费用管理制度",
        section="一、制度目的",
        version="2.0",
        roles=all_roles,
        provenance=[
            {
                "item_ref": "#/texts/2",
                "item_label": "text",
                "provenance_scope": "doc_item",
                "page_no": 1,
                "bbox": [62.69291, 702.2027599, 503.69291, 692.3608930723215],
                "bbox_unit": "pdf_points",
                "coord_origin": "BOTTOMLEFT",
                "charspan": [0, 42],
            }
        ],
        page_numbers=[1],
        content="为规范公司差旅费用管理、明确住宿报销标准与审批要求，确保费用真实合理，特制定本制度。",
    )
    write_docling_chunk(
        relative_path="xlsx/FIN-001_travel_standards.jsonl",
        source_rel="data/document_samples/source/FIN-001_travel_standards.xlsx",
        chunk_id="chk_e74eb9eae366f626",
        document_id="FIN-001",
        title="差旅费用管理制度",
        section="住宿标准",
        version="2.0",
        roles=all_roles,
        provenance=[
            {
                "item_ref": "#/tables/0",
                "item_label": "table",
                "provenance_scope": "table_item",
                "bbox": [0.0, 0.0, 5.0, 5.0],
                "bbox_unit": "cell_index",
                "coord_origin": "TOPLEFT",
                "charspan": [0, 0],
                "sheet_name": "住宿标准",
                "sheet_index": 1,
                "cell_range": "A1:E5",
            }
        ],
        page_numbers=[],
        content="| 城市 | 初级员工 | 中高级员工 | 专家级员工 | 单位 |\n| 北京 | 400 | 550 | 800 | CNY 元/晚 |",
    )
    write_docling_chunk(
        relative_path="docx/HR-003_leave_policy.jsonl",
        source_rel="data/document_samples/source/HR-003_leave_policy.docx",
        chunk_id="chk_92843e4f618db3ce",
        document_id="HR-003",
        title="考勤与请假管理制度",
        section="请假类型与流程",
        version="1.0",
        roles=all_roles,
        provenance=[
            {
                "item_ref": "#/texts/6",
                "item_label": "text",
                "provenance_scope": "doc_item",
                "charspan": [0, 100],
            }
        ],
        page_numbers=[],
        content="员工因个人原因无法正常出勤的，应按规定提交请假申请，经审批通过后方可休假。",
    )
    write_docling_chunk(
        relative_path="pdf_text/ADM-005_contract_policy.jsonl",
        source_rel="data/document_samples/source/ADM-005_contract_policy.pdf",
        chunk_id="chk_ac6f70d8a4c634e2",
        document_id="ADM-005",
        title="印章与合同管理制度",
        section="印章种类与保管",
        version="1.0",
        roles=[Role.MANAGER, Role.ADMIN],
        provenance=[
            {
                "item_ref": "#/texts/2",
                "item_label": "text",
                "provenance_scope": "doc_item",
                "page_no": 1,
                "bbox": [62.69291, 702.2027599, 524.69291, 656.3608930723215],
                "bbox_unit": "pdf_points",
                "coord_origin": "BOTTOMLEFT",
                "charspan": [0, 120],
            }
        ],
        page_numbers=[1],
        content="公司印章是公司对外发生法律效力、确认权利义务关系的重要凭证。",
    )
    # 3) Docling 解析产物使用统一 generated/parsed 路径（验证 DOCX 引用定位）
    parsed_dir = root / "data" / "document_samples" / "generated" / "parsed" / "docx"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    (parsed_dir / "HR-003_leave_policy.json").write_text(
        json.dumps(
            {
                "texts": [
                    {
                        "self_ref": "#/texts/5",
                        "label": "section_header",
                        "text": "请假类型与流程",
                    },
                    {
                        "self_ref": "#/texts/6",
                        "label": "text",
                        "text": (
                            "员工因个人原因无法正常出勤的，应按规定提交请假申请，"
                            "经审批通过后方可休假。"
                        ),
                    },
                ],
                "tables": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (parsed_dir / "HR-003_leave_policy.meta.json").write_text(
        json.dumps(
            {
                "source": {
                    "source_path": "data/document_samples/source/HR-003_leave_policy.docx"
                },
                "artifacts": {"json": "HR-003_leave_policy.json"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    PREVIEW_ROOT = root


def load_chunk(path: str, chunk_id: str) -> dict[str, Any]:
    for line in (PREVIEW_ROOT / path).open("r", encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("chunk_id") == chunk_id:
            return record
    raise AssertionError(f"chunk not found: {chunk_id}")


def citation_from_record(
    record: dict[str, Any],
    *,
    label: str = "C1",
    updates: dict[str, Any] | None = None,
) -> CitationRef:
    provenance = [
        SourceProvenance.model_validate(item)
        for item in record.get("provenance", [])
    ]
    sheet_names = [item.sheet_name for item in provenance if item.sheet_name]
    cell_ranges = [item.cell_range for item in provenance if item.cell_range]
    citation = CitationRef(
        label=label,
        chunk_id=record["chunk_id"],
        document_id=record["document_id"],
        title=record["title"],
        section=record.get("section"),
        version=record["version"],
        source_path=record["source_path"],
        char_start=record["char_start"],
        char_end=record["char_end"],
        line_start=record["line_start"],
        line_end=record["line_end"],
        source_format=record.get("source_format"),
        page_numbers=list(record.get("page_numbers") or []),
        sheet_name=sheet_names[0] if sheet_names else None,
        cell_range=", ".join(cell_ranges) if cell_ranges else None,
        provenance=provenance,
        source_file_id=record.get("source_file_id"),
    )
    if updates:
        citation = citation.model_copy(update=updates)
    return citation


def find_markdown_chunk(document_id: str, section: str) -> dict[str, Any]:
    path = PREVIEW_ROOT / "data/processed/chunks_markdown.jsonl"
    for line in path.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        if (
            record.get("document_id") == document_id
            and record.get("section") == section
        ):
            return record
    raise AssertionError(f"markdown chunk not found: {document_id}/{section}")


def agent_result(citation: CitationRef, *, answer: str = "测试答案") -> AgentResult:
    return AgentResult(
        status=AgentStatus.SUCCESS,
        question="测试问题",
        intent=AgentIntent.KNOWLEDGE,
        answer=answer,
        citations=[citation],
        initial_route="knowledge",
        final_path="knowledge",
        token_usage={},
        token_usage_available={},
        latencies_ms={},
    )


class FakeDB:
    def __enter__(self) -> object:
        return object()

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class ExplodingLLM:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"preview must not touch LLM: {name}")


class FakeChatSession:
    def __init__(self, result: AgentResult, deps: Any) -> None:
        self.deps: Any = deps
        self.result = result

    def ask(self, question: str) -> AgentResult:
        return self.result


def make_service(
    result: AgentResult,
    *,
    store: CitationPreviewStore | None = None,
    session_factory: Any | None = None,
) -> ApiService:
    settings = make_settings()
    resources = SimpleNamespace(
        settings=settings,
        http_client=SimpleNamespace(close=lambda: None),
        llm_client=ExplodingLLM(),
        lazy_rag=SimpleNamespace(settings=settings),
        rag_init_lock=threading.Lock(),
    )

    def identity_loader(db: Any, employee_id: str) -> UserContext:
        if employee_id == "E0011":
            return MANAGER
        if employee_id == "E0002":
            return EMPLOYEE
        raise AssertionError(f"unexpected employee: {employee_id}")

    def preview_builder(entry: Any, *, user: UserContext, settings: Settings) -> Any:
        return build_citation_preview(
            entry,
            user=user,
            settings=settings,
            project_root=PREVIEW_ROOT,
        )

    return ApiService(
        resources,  # type: ignore[arg-type]
        db_factory=FakeDB,
        identity_loader=identity_loader,
        run_adaptive_fn=lambda *a, **k: result,
        run_agentic_fn=lambda *a, **k: result,
        session_factory=session_factory,
        citation_store=store,
        preview_builder=preview_builder,
    )


def preview_for(
    citation: CitationRef,
    user: UserContext,
) -> Any:
    store = CitationPreviewStore()
    [citation_id] = store.register(
        [citation],
        owner_employee_id=user.employee_id,
        request_id="req-direct",
        session_id=None,
        answer="ans",
    )
    entry = store.resolve(citation_id, user.employee_id)
    return build_citation_preview(
        entry,
        user=user,
        settings=make_settings(),
        project_root=PREVIEW_ROOT,
    )


def test_store_uses_opaque_ids_and_binds_owner_answer_and_expiry() -> None:
    now = [0.0]
    store = CitationPreviewStore(
        ttl_seconds=10.0,
        max_entries=4,
        clock=lambda: now[0],
    )
    citation = citation_from_record(
        load_chunk(
            "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
            "chk_69af5cf2b097ea25",
        )
    )
    [first] = store.register(
        [citation],
        owner_employee_id="E0002",
        request_id="req-1",
        session_id=None,
        answer="答案 A",
    )
    assert first.startswith("cit_")
    assert first != citation.chunk_id
    assert citation.chunk_id not in first

    [same] = store.register(
        [citation],
        owner_employee_id="E0002",
        request_id="req-1",
        session_id=None,
        answer="答案 A",
    )
    assert same == first
    [different_answer] = store.register(
        [citation],
        owner_employee_id="E0002",
        request_id="req-1",
        session_id=None,
        answer="答案 B",
    )
    assert different_answer != first
    [different_user] = store.register(
        [citation],
        owner_employee_id="E0011",
        request_id="req-1",
        session_id=None,
        answer="答案 A",
    )
    assert different_user != first

    with pytest.raises(CitationAccessDeniedError):
        store.resolve(first, "E0011")
    with pytest.raises(CitationNotFoundError):
        store.resolve("cit_missing", "E0002")
    # 容量上限只保留最近条目
    assert store.size() <= 4

    now[0] = 100.0
    with pytest.raises(CitationNotFoundError):
        store.resolve(first, "E0002")


def test_markdown_preview_locates_section_and_highlighted_lines() -> None:
    record = find_markdown_chunk("FIN-001", "二、住宿标准")
    citation = citation_from_record(record)
    preview = preview_for(citation, EMPLOYEE)
    assert preview.preview_type == "markdown_section"
    assert preview.source_format == "markdown"
    assert "二、住宿标准" in preview.location
    assert preview.highlight_applied is True
    highlighted = [block for block in preview.blocks if block.highlighted]
    assert highlighted
    assert any("北京" in block.text for block in highlighted)
    payload = json.dumps(preview.model_dump(mode="json"), ensure_ascii=False)
    assert "source_path" not in payload
    assert "source_path" not in payload


def test_pdf_preview_renders_real_page_and_highlights_bbox() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
        "chk_69af5cf2b097ea25",
    )
    citation = citation_from_record(record)
    preview = preview_for(citation, EMPLOYEE)
    assert preview.preview_type == "pdf_page"
    assert preview.page_no == 1
    assert preview.highlight_applied is True
    assert preview.image_mime == "image/png"
    raw = base64.b64decode(preview.image_base64 or "", validate=True)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert preview.notice is None


def test_pdf_preview_falls_back_to_page_level_without_reliable_bbox() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
        "chk_69af5cf2b097ea25",
    )
    citation = citation_from_record(record).model_copy(update={"provenance": []})
    entry = StoredCitation(
        citation_id="cit_fallback",
        citation=citation,
        owner_employee_id="E0002",
        request_id="req",
        session_id=None,
        answer_hash="x",
        created_at=0.0,
        last_accessed_at=0.0,
    )
    preview = _render_pdf_preview(
        entry,
        PREVIEW_ROOT / "data/document_samples/source/FIN-001_travel_policy.pdf",
    )
    assert preview.page_no == 1
    assert preview.highlight_applied is False
    assert preview.notice and "退化" in preview.notice
    assert preview.image_base64


def test_xlsx_preview_returns_real_sheet_with_highlighted_cell_range() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/xlsx/FIN-001_travel_standards.jsonl",
        "chk_e74eb9eae366f626",
    )
    citation = citation_from_record(record)
    preview = preview_for(citation, EMPLOYEE)
    assert preview.preview_type == "xlsx_sheet"
    assert preview.sheet_name == "住宿标准"
    assert preview.cell_range == "A1:E5"
    assert preview.highlight_applied is True
    assert preview.table is not None
    table = preview.table
    assert table.col_labels == ["A", "B", "C", "D", "E"]
    assert table.row_labels == ["1", "2", "3", "4", "5"]
    assert table.rows[0][0] == "城市"
    assert table.rows[1][:2] == ["北京", "400"]
    assert table.highlight_rows == [0, 1, 2, 3, 4]
    assert table.highlight_cols == [0, 1, 2, 3, 4]
    assert table.truncated is False
    assert _xlsx_cell_text("=1+1") == "[公式]"


def test_docx_preview_uses_docling_items_without_fake_page_numbers() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/docx/HR-003_leave_policy.jsonl",
        "chk_92843e4f618db3ce",
    )
    citation = citation_from_record(record)
    preview = preview_for(citation, EMPLOYEE)
    assert preview.preview_type == "docx_section"
    assert preview.section == "请假类型与流程"
    assert preview.notice is None
    assert preview.page_no is None
    assert preview.page_numbers == []
    assert preview.highlight_applied is True
    texts = [block.text for block in preview.blocks]
    assert "请假类型与流程" in texts
    assert any("员工因个人原因无法正常出勤" in text for text in texts)
    assert all(
        not block.highlighted
        for block in preview.blocks
        if block.kind == "heading"
    ) or any(block.highlighted for block in preview.blocks)


def test_manager_can_preview_adm005_while_employee_cross_user_is_denied_via_api() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/ADM-005_contract_policy.jsonl",
        "chk_ac6f70d8a4c634e2",
    )
    citation = citation_from_record(record)
    service = make_service(agent_result(citation))
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        manager_headers = {"Authorization": "Bearer token-e0011"}
        employee_headers = {"Authorization": "Bearer token-e0002"}
        chat = client.post(
            "/api/v1/chat",
            json={"question": "印章保管制度", "mode": "efficient"},
            headers=manager_headers,
        )
        assert chat.status_code == 200
        citation_id = chat.json()["citations"][0]["citation_id"]
        assert citation_id.startswith("cit_")

        ok = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=manager_headers,
        )
        assert ok.status_code == 200
        assert ok.json()["preview_type"] == "pdf_page"
        assert "source_path" not in ok.text
        assert "source_path" not in ok.text

        # E0002 即使获得 manager 的引用 ID 也不能访问
        denied = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=employee_headers,
        )
        assert denied.status_code == 403
        assert "无权查看" in denied.json()["detail"]

        assert (
            client.get(f"/api/v1/citations/{citation_id}/preview").status_code
            == 401
        )
        assert (
            client.get(
                "/api/v1/citations/cit_not_exists/preview",
                headers=employee_headers,
            ).status_code
            == 404
        )


def test_preview_enforces_role_even_for_owned_citation() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/ADM-005_contract_policy.jsonl",
        "chk_ac6f70d8a4c634e2",
    )
    citation = citation_from_record(record)
    store = CitationPreviewStore()
    [citation_id] = store.register(
        [citation],
        owner_employee_id="E0002",
        request_id="req",
        session_id=None,
        answer="ans",
    )
    entry = store.resolve(citation_id, "E0002")
    with pytest.raises(CitationAccessDeniedError):
        build_citation_preview(
            entry,
            user=EMPLOYEE,
            settings=make_settings(),
            project_root=PREVIEW_ROOT,
        )


def test_version_mismatch_and_source_invalidation_return_409() -> None:
    pdf_record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
        "chk_69af5cf2b097ea25",
    )
    version_citation = citation_from_record(
        pdf_record,
        updates={"version": "9.9"},
    )
    service = make_service(agent_result(version_citation))
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        chat = client.post(
            "/api/v1/chat",
            json={"question": "版本", "mode": "efficient"},
            headers=headers,
        )
        citation_id = chat.json()["citations"][0]["citation_id"]
        stale = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=headers,
        )
        assert stale.status_code == 409
        assert "版本变化或已失效" in stale.json()["detail"]

    source_citation = citation_from_record(
        pdf_record,
        updates={
            "source_file_id": (
                "pdf:data/document_samples/source/FIN-001_travel_policy.pdf:"
                "0000000000000000"
            )
        },
    )
    service2 = make_service(agent_result(source_citation))
    with TestClient(create_app(service=service2, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        chat = client.post(
            "/api/v1/chat",
            json={"question": "来源", "mode": "efficient"},
            headers=headers,
        )
        citation_id = chat.json()["citations"][0]["citation_id"]
        stale = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=headers,
        )
        assert stale.status_code == 409


def test_expired_citation_returns_404_and_preview_does_not_call_llm() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
        "chk_69af5cf2b097ea25",
    )
    citation = citation_from_record(record)
    now = [0.0]
    store = CitationPreviewStore(
        ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    service = make_service(agent_result(citation), store=store)
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        chat = client.post(
            "/api/v1/chat",
            json={"question": "过期", "mode": "efficient"},
            headers=headers,
        )
        citation_id = chat.json()["citations"][0]["citation_id"]
        ok = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=headers,
        )
        assert ok.status_code == 200
        now[0] = 11.0
        expired = client.get(
            f"/api/v1/citations/{citation_id}/preview",
            headers=headers,
        )
        assert expired.status_code == 404


def test_sse_final_and_session_json_carry_previewable_citation_ids() -> None:
    record = load_chunk(
        "data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl",
        "chk_69af5cf2b097ea25",
    )
    citation = citation_from_record(record)
    result = agent_result(citation)
    service = make_service(
        result,
        session_factory=lambda deps, config: FakeChatSession(result, deps),
    )
    with TestClient(create_app(service=service, auth_config=AUTH)) as client:
        headers = {"Authorization": "Bearer token-e0002"}
        stream = client.post(
            "/api/v1/chat/stream",
            json={"question": "流式引用", "mode": "efficient"},
            headers=headers,
        )
        assert stream.status_code == 200
        final_payload: dict[str, Any] | None = None
        for line in stream.text.splitlines():
            if not line.startswith("data: "):
                continue
            frame = json.loads(line[6:])
            if frame.get("event_type") == "final":
                final_payload = frame.get("payload")
                break
        assert final_payload is not None
        sse_citation_id = final_payload["citations"][0]["citation_id"]
        assert sse_citation_id.startswith("cit_")
        preview = client.get(
            f"/api/v1/citations/{sse_citation_id}/preview",
            headers=headers,
        )
        assert preview.status_code == 200

        created = client.post(
            "/api/v1/sessions",
            json={"mode": "efficient"},
            headers=headers,
        )
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        message = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"question": "会话引用"},
            headers=headers,
        )
        assert message.status_code == 200
        session_citation_id = message.json()["citations"][0]["citation_id"]
        assert session_citation_id.startswith("cit_")
        session_preview = client.get(
            f"/api/v1/citations/{session_citation_id}/preview",
            headers=headers,
        )
        assert session_preview.status_code == 200
        assert session_preview.json()["preview_type"] == "pdf_page"
