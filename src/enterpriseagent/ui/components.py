"""Streamlit 展示组件：答案、引用、轨迹、Token 与诊断信息。"""

from __future__ import annotations

import base64
import binascii
import hashlib
import html
import math
from contextlib import suppress
from typing import Any

import streamlit as st

STATUS_LABELS: dict[str, str] = {
    "success": "成功（success）",
    "permission_denied": "权限拒绝（permission_denied）",
    "insufficient_evidence": "证据不足（insufficient_evidence）",
    "not_found": "未找到记录（not_found）",
    "clarification_required": "需要澄清（clarification_required）",
    "budget_exhausted": "预算耗尽（budget_exhausted）",
    "cancelled": "已取消（cancelled）",
    "deadline_exceeded": "请求超时（deadline_exceeded）",
    "partial_evidence": "部分证据（partial_evidence）",
    "unsupported": "不支持（unsupported）",
    "error": "执行错误（error）",
}

PRODUCT_STATUS_LABELS: dict[str, str] = {
    "success": "已完成",
    "permission_denied": "权限不足",
    "insufficient_evidence": "证据不足",
    "not_found": "未找到记录",
    "clarification_required": "需要补充信息",
    "budget_exhausted": "已达到处理上限",
    "cancelled": "已取消",
    "deadline_exceeded": "请求超时",
    "partial_evidence": "部分完成",
    "unsupported": "暂不支持",
    "error": "执行异常",
}

PRODUCT_VERIFICATION_LABELS: dict[str, str] = {
    "passed": "已通过",
    "skipped": "已跳过",
    "repaired": "修复后通过",
    "blocked": "已阻断",
    "uncertain": "证据不足",
    "error": "验证异常",
}

TERMINATION_LABELS: dict[str, str] = {
    "budget_exhausted": "预算/轮次耗尽（budget_exhausted）",
    "error": "执行错误（error）",
    "no_new_evidence": "无新增证据（no_new_evidence）",
    "permission_denied": "权限拒绝（permission_denied）",
    "not_found": "未找到记录（not_found）",
    "unsupported": "不支持（unsupported）",
    "clarification_required": "需要澄清（clarification_required）",
    "evidence_sufficient": "证据充分（evidence_sufficient）",
    "model_finished": "模型完成（model_finished）",
    "insufficient_evidence": "证据不足（insufficient_evidence）",
    "missing_required_facts": "缺少必要事实（missing_required_facts）",
    "required_facts_satisfied": "必要事实已满足（required_facts_satisfied）",
    "deadline_exceeded": "请求超时（deadline_exceeded）",
    "cancelled": "已取消（cancelled）",
}

VERIFICATION_LABELS: dict[str, str] = {
    "passed": "passed（通过；不代表答案绝对正确）",
    "skipped": "skipped（功能已启用但本次跳过，未执行验证，不代表通过）",
    "repaired": "repaired（依据现有证据修复后通过）",
    "blocked": "blocked（修复后仍未通过，已阻断）",
    "uncertain": "uncertain（证据不足，已安全拒答）",
    "error": "error（验证执行失败或服务异常，结果未确认）",
}

READINESS_COMPONENT_LABELS: tuple[tuple[str, str], ...] = (
    ("api", "API"),
    ("mysql", "MySQL"),
    ("qdrant", "Qdrant"),
    ("llm_configuration", "LLM 配置"),
)
READINESS_STATUS_LABELS: dict[str, str] = {
    "ready": "就绪",
    "unavailable": "不可用",
    "unchecked": "未检查",
}
READINESS_OVERALL_LABELS: dict[str, str] = {
    "ready": "就绪",
    "degraded": "降级",
    "unavailable": "不可用",
}
SOURCE_FORMAT_LABELS: dict[str, str] = {
    "pdf": "PDF",
    "xlsx": "Excel（xlsx）",
    "docx": "Word（docx）",
    "markdown": "Markdown",
}


def status_text(status: str | None) -> str:
    if not status:
        return "未知状态"
    return STATUS_LABELS.get(status, status)


def product_status_text(status: str | None) -> str:
    """面向主界面的产品化状态文案；未知状态不暴露原始内部值。"""

    if not status:
        return "未知状态"
    return PRODUCT_STATUS_LABELS.get(status, "未知状态")


def _status_kind(status: Any) -> str:
    if status == "success":
        return "ok"
    if status in {"permission_denied", "error", "deadline_exceeded"}:
        return "err"
    return "warn"


def product_verification_text(status: str | None) -> str:
    if status is None:
        return "未启用"
    return PRODUCT_VERIFICATION_LABELS.get(status, "未知状态")


def verification_state(status: str | None) -> str:
    """区分未启用、已启用但跳过、已执行、失败与未知状态。"""

    if status is None:
        return "disabled"
    if status == "skipped":
        return "skipped"
    if status in {"passed", "repaired", "blocked", "uncertain"}:
        return "executed"
    if status == "error":
        return "error"
    return "unknown"


def verification_text(status: str | None) -> str:
    if status is None:
        return "未启用（功能未开启）"
    if status in VERIFICATION_LABELS:
        return VERIFICATION_LABELS[status]
    return "未知状态（无法确认验证结果）"


def readiness_text(value: Any) -> str:
    if isinstance(value, str) and value in READINESS_STATUS_LABELS:
        return READINESS_STATUS_LABELS[value]
    return "未检查"


def overall_readiness_text(value: Any) -> str:
    if isinstance(value, str) and value in READINESS_OVERALL_LABELS:
        return READINESS_OVERALL_LABELS[value]
    return "未知"


def render_readiness_panel(readiness: dict[str, Any] | None) -> None:
    """侧边栏最小只读依赖状态；仅展示有限枚举，不展示地址/凭证/异常。"""

    st.markdown("**服务就绪状态**")
    data = readiness if isinstance(readiness, dict) else {}
    lines = [
        f"- {label}：{readiness_text(data.get(key))}"
        for key, label in READINESS_COMPONENT_LABELS
    ]
    st.markdown("\n".join(lines), unsafe_allow_html=False)
    if isinstance(readiness, dict):
        overall = readiness.get("overall")
        if overall is not None:
            st.caption(f"整体状态：{overall_readiness_text(overall)}")
    else:
        st.caption("未检查：点击“刷新就绪状态”手动检查。")


def format_latency(latencies: dict[str, Any] | None) -> str:
    if not latencies:
        return "不可用"
    value = latencies.get("total_ms")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "不可用"
    if not math.isfinite(float(value)):
        return "不可用"
    return f"{float(value):,.1f}ms"


def build_token_rows(
    token_usage: dict[str, Any] | None,
    token_usage_available: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """按服务阶段展示 Token；未知/不可用不显示为 0，不做重复累加。"""

    usage = token_usage or {}
    available = token_usage_available or {}
    keys = list(dict.fromkeys([*usage.keys(), *available.keys()]))
    rows: list[dict[str, str]] = []
    for key in keys:
        is_available = available.get(key) is True and key in usage
        raw_value = usage.get(key)
        if (
            is_available
            and isinstance(raw_value, int)
            and not isinstance(raw_value, bool)
        ):
            value = f"{raw_value:,}"
            state = "可用"
        else:
            value = "不可用"
            state = "不可用/缺失"
        rows.append({"阶段/Token键": str(key), "Token": value, "可用性": state})
    return rows


def build_latency_rows(latencies_ms: dict[str, Any] | None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for key, value in (latencies_ms or {}).items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            continue
        rows.append({"阶段": str(key), "耗时(ms)": f"{float(value):,.1f}"})
    return rows


def render_notice(notice: dict[str, str] | None) -> None:
    if not notice:
        return
    kind = notice.get("type", "info")
    message = notice.get("message", "")
    if kind == "error":
        st.error(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "success":
        st.toast(message)
    else:
        st.toast(message)


def render_markdown_safe(text: str) -> None:
    """默认禁止不受信任 HTML 执行。"""

    st.markdown(text or "（无回答内容）", unsafe_allow_html=False)


def render_welcome_state() -> None:
    """空对话欢迎卡片；有消息或正在生成时不会渲染。"""

    st.markdown(
        """
<div class="ea-welcome">
  <h2>您好，请问有什么可以帮您？</h2>
  <p>我可以基于企业制度知识库与您授权范围内的业务数据，提供可溯源的问答与分析。</p>
  <div class="ea-examples">
    <span class="ea-example">查询我的 2026 年年假余额</span>
    <span class="ea-example">差旅住宿标准是多少？</span>
    <span class="ea-example">查看我的报销审批进度</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _escape_markdown_cell(value: Any) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", " ")
        .strip()
    )


def _preview_table_markdown(table: dict[str, Any]) -> str:
    rows = table.get("rows")
    col_labels = table.get("col_labels")
    row_labels = table.get("row_labels")
    if not isinstance(rows, list) or not rows:
        return ""
    if not isinstance(col_labels, list):
        col_labels = []
    if not isinstance(row_labels, list):
        row_labels = []
    highlight_rows = {
        item
        for item in (table.get("highlight_rows") or [])
        if isinstance(item, int) and not isinstance(item, bool)
    }
    highlight_cols = {
        item
        for item in (table.get("highlight_cols") or [])
        if isinstance(item, int) and not isinstance(item, bool)
    }
    width = max(len(row) for row in rows if isinstance(row, list)) if rows else 0
    if width == 0:
        return ""
    header_cells = [
        _escape_markdown_cell(col_labels[index] if index < len(col_labels) else index + 1)
        for index in range(width)
    ]
    lines = [
        "| 行\\列 | " + " | ".join(header_cells) + " |",
        "| " + " | ".join(["---"] * (width + 1)) + " |",
    ]
    for row_index, row in enumerate(rows):
        if not isinstance(row, list):
            row = []
        cells: list[str] = []
        for col_index in range(width):
            value = _escape_markdown_cell(
                row[col_index] if col_index < len(row) else ""
            )
            if row_index in highlight_rows and col_index in highlight_cols:
                cells.append(f"**{value or ' '}**")
            else:
                cells.append(value)
        label = (
            row_labels[row_index]
            if row_index < len(row_labels)
            else str(row_index + 1)
        )
        lines.append(
            "| " + _escape_markdown_cell(label) + " | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def _preview_table_html(table: dict[str, Any]) -> str:
    """渲染安全的 XLSX 局部表格 HTML，突出高亮单元格。"""

    rows = table.get("rows")
    if not isinstance(rows, list) or not rows:
        return ""
    col_labels = table.get("col_labels")
    row_labels = table.get("row_labels")
    if not isinstance(col_labels, list):
        col_labels = []
    if not isinstance(row_labels, list):
        row_labels = []
    highlight_rows = {
        item
        for item in (table.get("highlight_rows") or [])
        if isinstance(item, int) and not isinstance(item, bool)
    }
    highlight_cols = {
        item
        for item in (table.get("highlight_cols") or [])
        if isinstance(item, int) and not isinstance(item, bool)
    }
    width = max(len(row) for row in rows if isinstance(row, list)) if rows else 0
    if width == 0:
        return ""
    header_cells = "".join(
        f"<th>{html.escape(str(col_labels[index] if index < len(col_labels) else index + 1))}</th>"
        for index in range(width)
    )
    body_rows: list[str] = []
    for row_index, row in enumerate(rows):
        values = row if isinstance(row, list) else []
        label = (
            row_labels[row_index]
            if row_index < len(row_labels)
            else str(row_index + 1)
        )
        cells: list[str] = []
        for col_index in range(width):
            raw_value = values[col_index] if col_index < len(values) else ""
            cell_classes: list[str] = []
            if row_index in highlight_rows and col_index in highlight_cols:
                cell_classes = ["ea-cell-hl"]
            elif row_index in highlight_rows or col_index in highlight_cols:
                cell_classes = ["ea-cell-dim"]
            class_attr = (
                f' class="{" ".join(cell_classes)}"' if cell_classes else ""
            )
            cells.append(
                f"<td{class_attr}>{html.escape(str(raw_value))}</td>"
            )
        body_rows.append(
            f"<tr><th>{html.escape(str(label))}</th>{''.join(cells)}</tr>"
        )
    return (
        '<div class="ea-table-wrap"><table class="ea-data-table">'
        f'<thead><tr><th></th>{header_cells}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _source_format_label(value: Any) -> str:
    text = str(value or "")
    return SOURCE_FORMAT_LABELS.get(text, text)


def render_citation_preview(preview: dict[str, Any]) -> None:
    """展示受保护的引用原文预览；所有文本以安全 Markdown/HTML 渲染。"""

    if not isinstance(preview, dict):
        st.caption("引用预览无可用内容")
        return
    label = str(preview.get("label") or "")
    title = str(preview.get("title") or "")
    document_id = str(preview.get("document_id") or "")
    version = str(preview.get("version") or "")
    source_format = str(preview.get("source_format") or "")
    location = str(preview.get("location") or "")
    st.markdown(
        f"**引用原文预览：[{label}] {title}**",
        unsafe_allow_html=False,
    )
    meta_parts = [part for part in (document_id, f"v{version}", _source_format_label(source_format)) if part]
    if meta_parts:
        st.caption(" · ".join(meta_parts))
    table = preview.get("table")
    table_caption_parts: list[str] = []
    if isinstance(table, dict):
        sheet_name = table.get("sheet_name") or preview.get("sheet_name")
        cell_range = preview.get("cell_range")
        if sheet_name:
            table_caption_parts.append(f"工作表：{sheet_name}")
        if cell_range:
            table_caption_parts.append(f"单元格：{cell_range}")
    if location and not table_caption_parts:
        st.caption(f"定位：{location}")
    notice = preview.get("notice")
    if isinstance(notice, str) and notice.strip():
        st.info(notice)
    image_base64 = preview.get("image_base64")
    if isinstance(image_base64, str) and image_base64:
        try:
            image_bytes = base64.b64decode(image_base64, validate=True)
        except (binascii.Error, ValueError):
            st.error("引用预览图片数据异常，无法显示。")
        else:
            st.image(
                image_bytes,
                caption=f"第 {preview.get('page_no') or '?'} 页原文",
            )
    if isinstance(table, dict):
        if table_caption_parts:
            st.caption(" / ".join(table_caption_parts))
        table_html = _preview_table_html(table)
        if table_html:
            st.markdown(table_html, unsafe_allow_html=True)
        else:
            st.caption("工作表预览为空")
        if table.get("truncated") is True:
            st.caption("表格已按预览上限截取。")
    blocks = preview.get("blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "paragraph")
            text = str(block.get("text") or "")
            if not text:
                continue
            highlighted = block.get("highlighted") is True
            if highlighted:
                st.markdown(
                    '<div class="ea-hl-label">引用定位</div>',
                    unsafe_allow_html=True,
                )
            if kind == "heading":
                st.markdown(f"### {text}", unsafe_allow_html=False)
            elif highlighted and kind != "table":
                quoted = "\n".join(
                    f"> {line}" if line.strip() else ">"
                    for line in text.splitlines()
                )
                st.markdown(quoted, unsafe_allow_html=False)
            else:
                st.markdown(text, unsafe_allow_html=False)


def _preview_error_text(error: Exception) -> str:
    user_message = getattr(error, "user_message", None)
    if callable(user_message):
        with suppress(Exception):
            message = str(user_message())
            if message:
                return message
    return "引用预览加载失败，请稍后重试"


def _citation_meta_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    document_id = item.get("document_id")
    if document_id:
        parts.append(str(document_id))
    section = item.get("section")
    if section:
        parts.append(str(section))
    version = item.get("version")
    if version:
        parts.append(f"v{version}")
    source_format = item.get("source_format")
    if source_format:
        parts.append(_source_format_label(source_format))
    page_numbers = item.get("page_numbers")
    if isinstance(page_numbers, list) and page_numbers:
        parts.append("页码 " + ",".join(str(page) for page in page_numbers))
    sheet_name = item.get("sheet_name")
    if sheet_name:
        parts.append(f"工作表 {sheet_name}")
    cell_range = item.get("cell_range")
    if cell_range:
        parts.append(f"单元格 {cell_range}")
    return " · ".join(parts)


def render_citations(
    citations: list[dict[str, Any]] | None,
    *,
    preview_loader: Any | None = None,
    message_scope: str = "",
    answer_key: str = "",
) -> None:
    items = citations or []
    if not items:
        return
    st.markdown(
        f'<div class="ea-section-title">参考来源 '
        f'<span class="ea-count">{len(items)}</span></div>',
        unsafe_allow_html=True,
    )
    current_state_keys: set[str] = set()
    for index, item in enumerate(items):
        label = str(item.get("label", "") or "")
        title = str(item.get("title", "") or "")
        citation_id = item.get("citation_id")
        can_preview = (
            isinstance(citation_id, str)
            and bool(citation_id)
            and callable(preview_loader)
        )
        state_key = f"{message_scope}|{answer_key}|{citation_id}|{label}|{index}"
        button_key = (
            "cite_preview_btn_"
            + hashlib.sha256(state_key.encode("utf-8")).hexdigest()[:16]
        )
        with st.container(border=True):
            if can_preview:
                col_info, col_action = st.columns(
                    [5, 2],
                    vertical_alignment="center",
                )
            else:
                col_info = st.container()
            with col_info:
                st.markdown(
                    f'<div class="ea-cite-title">'
                    f'<span class="ea-cite-label">{html.escape(label)}</span>'
                    f"{html.escape(title)}</div>",
                    unsafe_allow_html=True,
                )
                meta_text = _citation_meta_text(item)
                if meta_text:
                    st.markdown(
                        f'<div class="ea-cite-meta">{html.escape(meta_text)}</div>',
                        unsafe_allow_html=True,
                    )
            if can_preview:
                current_state_keys.add(state_key)
                with col_action:
                    if st.button(
                        "查看原文预览",
                        key=button_key,
                        use_container_width=True,
                    ):
                        try:
                            payload = preview_loader(citation_id)
                        except Exception as error:  # noqa: BLE001
                            st.session_state["citation_preview_state"] = {
                                "key": state_key,
                                "error": _preview_error_text(error),
                            }
                        else:
                            st.session_state["citation_preview_state"] = {
                                "key": state_key,
                                "payload": payload,
                            }
    state = st.session_state.get("citation_preview_state")
    if (
        isinstance(state, dict)
        and isinstance(state.get("key"), str)
        and state["key"] in current_state_keys
    ):
        error_message = state.get("error")
        if isinstance(error_message, str) and error_message:
            st.error(error_message)
        else:
            payload = state.get("payload")
            if isinstance(payload, dict):
                with st.container(border=True):
                    render_citation_preview(payload)
            else:
                st.caption("引用预览无可用内容")


def render_tool_trace(tool_trace: list[dict[str, Any]] | None) -> None:
    items = tool_trace or []
    if not items:
        return
    with st.expander(f"Agent 执行轨迹（{len(items)}）", expanded=False):
        rows = [
            {
                "工具": str(item.get("tool_name", "")),
                "状态": str(item.get("status") or "—"),
                "目的": str(item.get("purpose") or "—"),
            }
            for item in items
        ]
        st.table(rows)


def render_token_usage(
    token_usage: dict[str, Any] | None,
    token_usage_available: dict[str, Any] | None,
) -> None:
    rows = build_token_rows(token_usage, token_usage_available)
    if not rows:
        return
    with st.expander("Token 使用（分阶段，不重复累加）", expanded=False):
        st.table(rows)


def render_latency_details(latencies_ms: dict[str, Any] | None) -> None:
    rows = build_latency_rows(latencies_ms)
    if not rows:
        return
    with st.expander("耗时明细", expanded=False):
        st.table(rows)


def _diagnostic_count(value: Any, *, unavailable: str = "不可用") -> str:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return unavailable
    return f"{value:,}"


def _diagnostic_latency(value: Any, *, unavailable: str = "不可用") -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return unavailable
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return unavailable
    return f"{number:,.1f}ms"


def _diagnostic_bool(value: Any, *, unavailable: str = "不可用") -> str:
    if not isinstance(value, bool):
        return unavailable
    return "是" if value else "否"


def termination_text(reason: Any) -> str:
    if not isinstance(reason, str) or not reason:
        return "未启用/无提前终止"
    return TERMINATION_LABELS.get(reason, "不可用")


def render_agent_diagnostics(response: dict[str, Any]) -> None:
    """默认折叠的 Agent 运行详情；仅展示安全白名单字段，不渲染原始文本/JSON。"""

    status = response.get("status")
    route_initial = response.get("initial_route") or "—"
    route_final = response.get("final_path") or "—"
    diagnostics = response.get("agent_diagnostics")
    verification_status = response.get("verification_status")
    with st.expander("Agent 运行详情", expanded=False):
        st.caption(f"业务状态：{status_text(status)}")
        st.caption(f"路由路径：{route_initial} → {route_final}")
        st.caption(f"在线验证：{verification_text(verification_status)}")
        if not isinstance(diagnostics, dict):
            st.caption("当前 API 未返回 Agent 运行详情（旧版接口兼容模式）")
        else:
            verifier_state = verification_state(verification_status)
            if verifier_state == "disabled":
                verifier_unavailable = "未启用"
            elif verifier_state == "skipped":
                verifier_unavailable = "本次跳过"
            else:
                verifier_unavailable = "不可用"
            st.markdown("**运行与工具/检索计数**", unsafe_allow_html=False)
            st.table(
                [
                    {
                        "项目": "决策轮数",
                        "值": _diagnostic_count(diagnostics.get("iterations")),
                    },
                    {
                        "项目": "Router 调用 / 耗时",
                        "值": (
                            f"{_diagnostic_count(diagnostics.get('router_calls'))} / "
                            f"{_diagnostic_latency(diagnostics.get('router_latency_ms'))}"
                        ),
                    },
                    {
                        "项目": "工具请求/执行/跳过/重复",
                        "值": (
                            f"{_diagnostic_count(diagnostics.get('requested_tool_call_count'))} / "
                            f"{_diagnostic_count(diagnostics.get('executed_tool_call_count'))} / "
                            f"{_diagnostic_count(diagnostics.get('skipped_tool_call_count'))} / "
                            f"{_diagnostic_count(diagnostics.get('duplicate_tool_call_count'))}"
                        ),
                    },
                    {
                        "项目": "检索请求/实际",
                        "值": (
                            f"{_diagnostic_count(diagnostics.get('requested_retrieval_count'))} / "
                            f"{_diagnostic_count(response.get('retrieval_count'))}"
                        ),
                    },
                    {
                        "项目": "重复检索 / 无进展",
                        "值": (
                            f"{_diagnostic_count(diagnostics.get('repeated_retrieval_count'))} / "
                            f"{_diagnostic_count(diagnostics.get('no_progress_count'))}"
                        ),
                    },
                    {
                        "项目": "提前终止 / 安全终止原因",
                        "值": (
                            f"{_diagnostic_bool(diagnostics.get('early_termination_triggered'))} / "
                            f"{termination_text(diagnostics.get('termination_reason'))}"
                        ),
                    },
                ]
            )
            st.markdown("**证据增益计数**", unsafe_allow_html=False)
            gain = diagnostics.get("evidence_gain")
            if not isinstance(gain, dict):
                st.caption("证据增益：未启用/不可用")
            else:
                st.table(
                    [
                        {
                            "项目": "知识检索尝试",
                            "值": _diagnostic_count(gain.get("knowledge_retrieval_attempts")),
                        },
                        {
                            "项目": "新增 / 重复 Chunk",
                            "值": (
                                f"{_diagnostic_count(gain.get('new_chunks'))} / "
                                f"{_diagnostic_count(gain.get('duplicate_chunks'))}"
                            ),
                        },
                        {
                            "项目": "抑制的重复检索",
                            "值": _diagnostic_count(gain.get("suppressed_retrieval_count")),
                        },
                        {
                            "项目": "业务新事实/重复事实/失败查询",
                            "值": (
                                f"{_diagnostic_count(gain.get('business_new_facts'))} / "
                                f"{_diagnostic_count(gain.get('business_duplicate_facts'))} / "
                                f"{_diagnostic_count(gain.get('business_failed_queries'))}"
                            ),
                        },
                    ]
                )
            st.markdown("**在线验证（Verifier）**", unsafe_allow_html=False)
            st.table(
                [
                    {
                        "项目": "调用次数",
                        "值": _diagnostic_count(
                            diagnostics.get("verifier_calls"),
                            unavailable=verifier_unavailable,
                        ),
                    },
                    {
                        "项目": "耗时",
                        "值": _diagnostic_latency(
                            diagnostics.get("verifier_latency_ms"),
                            unavailable=verifier_unavailable,
                        ),
                    },
                    {
                        "项目": "矛盾 / 无依据计数",
                        "值": (
                            f"{_diagnostic_count(diagnostics.get('contradiction_count'), unavailable=verifier_unavailable)} / "
                            f"{_diagnostic_count(diagnostics.get('unsupported_claim_count'), unavailable=verifier_unavailable)}"
                        ),
                    },
                    {
                        "项目": "尝试修复 / 修复成功",
                        "值": (
                            f"{_diagnostic_bool(diagnostics.get('repair_attempted'), unavailable=verifier_unavailable)} / "
                            f"{_diagnostic_bool(diagnostics.get('repair_success'), unavailable=verifier_unavailable)}"
                        ),
                    },
                ]
            )
    render_token_usage(
        response.get("token_usage"),
        response.get("token_usage_available"),
    )
    render_latency_details(response.get("latencies_ms"))


def _safe_metric_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def build_compact_meta_html(response: dict[str, Any]) -> str:
    """回答后的紧凑信息条：状态、耗时、工具调用、检索与在线验证。"""

    status = response.get("status")
    parts: list[str] = [
        (
            f'<span class="ea-pill ea-pill-{_status_kind(status)}">'
            f"{html.escape(product_status_text(status))}</span>"
        )
    ]
    meta_items: list[str] = []
    latency = format_latency(response.get("latencies_ms"))
    if latency != "不可用":
        meta_items.append(f"耗时 {html.escape(latency)}")
    tool_calls = _safe_metric_count(response.get("tool_call_count"))
    if tool_calls:
        meta_items.append(f"工具调用 {tool_calls}")
    retrieval_count = _safe_metric_count(response.get("retrieval_count"))
    if retrieval_count:
        meta_items.append(f"知识检索 {retrieval_count}")
    verification_status = response.get("verification_status")
    if isinstance(verification_status, str) and verification_status:
        meta_items.append(
            f"在线验证 {html.escape(product_verification_text(verification_status))}"
        )
    for index, item in enumerate(meta_items):
        if index > 0:
            parts.append('<span class="ea-meta-dot"></span>')
        parts.append(f'<span class="ea-meta-item">{item}</span>')
    return f'<div class="ea-meta">{"".join(parts)}</div>'


def render_assistant_response(
    response: dict[str, Any],
    *,
    citation_preview_loader: Any | None = None,
    message_scope: str = "",
) -> None:
    render_markdown_safe(str(response.get("answer", "")))
    st.markdown(build_compact_meta_html(response), unsafe_allow_html=True)
    answer_key = str(
        response.get("request_id")
        or response.get("session_id")
        or message_scope
        or ""
    )
    render_citations(
        response.get("citations"),
        preview_loader=citation_preview_loader,
        message_scope=message_scope,
        answer_key=answer_key,
    )
    render_agent_diagnostics(response)
    render_tool_trace(response.get("tool_trace"))


def render_chat_messages(
    messages: list[dict[str, Any]],
    *,
    citation_preview_loader: Any | None = None,
) -> None:
    for index, message in enumerate(messages):
        role = message.get("role", "assistant")
        if role == "user":
            with st.chat_message("user"):
                render_markdown_safe(str(message.get("content", "")))
        else:
            with st.chat_message("assistant"):
                response = message.get("response")
                if isinstance(response, dict):
                    render_assistant_response(
                        response,
                        citation_preview_loader=citation_preview_loader,
                        message_scope=f"msg-{index}",
                    )
                else:
                    render_markdown_safe(str(message.get("content", "")))
