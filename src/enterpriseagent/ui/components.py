"""Streamlit 展示组件：答案、引用、轨迹、Token 与冻结实验摘要。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]

STATUS_LABELS: dict[str, str] = {
    "success": "成功（success）",
    "permission_denied": "权限拒绝（permission_denied）",
    "insufficient_evidence": "证据不足（insufficient_evidence）",
    "not_found": "未找到记录（not_found）",
    "clarification_required": "需要澄清（clarification_required）",
    "budget_exhausted": "预算耗尽（budget_exhausted）",
    "partial_evidence": "部分证据（partial_evidence）",
    "unsupported": "不支持（unsupported）",
    "error": "执行错误（error）",
}

VERIFICATION_LABELS: dict[str, str] = {
    "passed": "passed（通过；不代表答案绝对正确）",
    "skipped": "skipped（未执行/跳过，不代表验证通过）",
    "repaired": "repaired（依据现有证据修复后通过）",
    "blocked": "blocked（修复后仍未通过，已阻断）",
    "uncertain": "uncertain（证据不足，已安全拒答）",
    "error": "error（验证服务异常，未确认）",
}

TEST_SYSTEM_ROWS = [
    {"系统": "Naive RAG", "Test End-to-end Strict": "30/70（42.9%）", "Common Strict（37 题）": "30/37（81.1%）"},
    {"系统": "Advanced RAG", "Test End-to-end Strict": "27/70（38.6%）", "Common Strict（37 题）": "27/37（73.0%）"},
    {"系统": "Single Agent", "Test End-to-end Strict": "40/70（57.1%）", "Common Strict（37 题）": "28/37（75.7%）"},
    {"系统": "Agentic RAG", "Test End-to-end Strict": "51/70（72.9%）", "Common Strict（37 题）": "26/37（70.3%）"},
]

ABLATION_ROWS = [
    {"配置": "V0 原始 Agentic", "Dev Strict": "19/30（63.3%）", "Mean 延迟": "9,332.6ms", "LLM Token（30题）": "324,844"},
    {"配置": "V1 Adaptive（推荐默认）", "Dev Strict": "24/30（80.0%）", "Mean 延迟": "6,876.9ms", "LLM Token（30题）": "160,686"},
    {"配置": "V2 +Termination", "Dev Strict": "24/30（80.0%）", "Mean 延迟": "7,279.2ms", "LLM Token（30题）": "169,296"},
    {"配置": "V3 +Verifier", "Dev Strict": "22/30（73.3%）", "Mean 延迟": "11,798.8ms", "LLM Token（30题）": "239,257"},
    {"配置": "V4 增强验证模式", "Dev Strict": "24/30（80.0%）", "Mean 延迟": "11,590.2ms", "LLM Token（30题）": "227,989"},
]

FIGURES = [
    ("docs/figures/ablation/ablation_strict_success.svg", "V0–V4 Dev Strict Task Success（30 题/组）"),
    ("docs/figures/ablation/ablation_latency.svg", "V0–V4 延迟 Mean/P95"),
    ("docs/figures/ablation/ablation_llm_tokens.svg", "V0–V4 平均 LLM Token"),
    ("docs/figures/evaluation/test_common_strict_success.svg", "正式 Test Common（37 题）Strict Success"),
]


def status_text(status: str | None) -> str:
    if not status:
        return "未知状态"
    return STATUS_LABELS.get(status, status)


def verification_text(status: str | None) -> str:
    if status is None:
        return "未启用/无验证状态"
    return VERIFICATION_LABELS.get(status, status)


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
        st.success(message)
    else:
        st.info(message)


def render_markdown_safe(text: str) -> None:
    """默认禁止不受信任 HTML 执行。"""

    st.markdown(text or "（无回答内容）", unsafe_allow_html=False)


def render_citations(citations: list[dict[str, Any]] | None) -> None:
    items = citations or []
    with st.expander(f"知识引用（{len(items)}）", expanded=False):
        if not items:
            st.caption("无知识引用")
            return
        for item in items:
            label = item.get("label", "")
            document_id = item.get("document_id", "")
            title = item.get("title", "")
            section = item.get("section") or "—"
            version = item.get("version", "")
            st.markdown(
                f"- **[{label}]** {title}（{document_id} / {section} / v{version}）",
                unsafe_allow_html=False,
            )


def render_tool_trace(tool_trace: list[dict[str, Any]] | None) -> None:
    items = tool_trace or []
    with st.expander(f"Agent 执行轨迹（{len(items)}）", expanded=False):
        if not items:
            st.caption("无工具调用")
            return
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
    with st.expander("Token 使用（分阶段，不重复累加）", expanded=False):
        if not rows:
            st.caption("Token 统计不可用")
            return
        st.table(rows)


def render_latency_details(latencies_ms: dict[str, Any] | None) -> None:
    rows = build_latency_rows(latencies_ms)
    if not rows:
        return
    with st.expander("耗时明细", expanded=False):
        st.table(rows)


def render_assistant_response(response: dict[str, Any]) -> None:
    status = response.get("status")
    st.markdown(f"**状态**：{status_text(status)}", unsafe_allow_html=False)
    route_initial = response.get("initial_route") or "—"
    route_final = response.get("final_path") or "—"
    st.caption(f"执行路径：{route_initial} → {route_final}")
    st.markdown(f"**在线验证**：{verification_text(response.get('verification_status'))}", unsafe_allow_html=False)

    render_markdown_safe(str(response.get("answer", "")))

    col1, col2, col3 = st.columns(3)
    col1.metric("响应时间", format_latency(response.get("latencies_ms")))
    col2.metric("工具调用", int(response.get("tool_call_count") or 0))
    col3.metric("检索次数", int(response.get("retrieval_count") or 0))

    render_token_usage(
        response.get("token_usage"),
        response.get("token_usage_available"),
    )
    render_latency_details(response.get("latencies_ms"))
    render_citations(response.get("citations"))
    render_tool_trace(response.get("tool_trace"))


def render_chat_messages(messages: list[dict[str, Any]]) -> None:
    for index, message in enumerate(messages):
        role = message.get("role", "assistant")
        if role == "user":
            with st.chat_message("user"):
                render_markdown_safe(str(message.get("content", "")))
        else:
            with st.chat_message("assistant"):
                response = message.get("response")
                if isinstance(response, dict):
                    render_assistant_response(response)
                else:
                    render_markdown_safe(str(message.get("content", "")))


def render_experiments() -> None:
    st.subheader("冻结评估实验结果")
    st.caption("以下数值来自既有人工/自动冻结报告，不重新运行模型；详见 docs/evaluation_report.md 与 docs/ablation_report.md。")
    st.markdown("#### 正式 Test 留出集（原始四系统）", unsafe_allow_html=False)
    st.table(TEST_SYSTEM_ROWS)
    st.info(
        "原始 Agentic RAG 正式 Test End-to-end 成功率为 51/70 = 72.9%；"
        "Common（同一 37 题）Agentic 为 26/37 = 70.3%。"
    )
    st.markdown("#### Dev 五组消融（每配置 30 题，单次运行）", unsafe_allow_html=False)
    st.table(ABLATION_ROWS)
    st.warning(
        "Adaptive V1 Dev 消融成功率为 24/30 = 80.0%，这是 30 道 Dev 样本单次消融结果，"
        "不是优化后独立 Test 准确率；V1 Adaptive Routing 为推荐产品默认配置，"
        "V4 命名为增强验证模式，不保证准确率更高。"
    )
    st.caption("Termination 在本组未实际触发提前终止；Verifier 开销较高；Planning/Context 存在已记录退化；详见 docs/ablation_report.md。")
    st.markdown("#### 图表", unsafe_allow_html=False)
    for relative_path, caption in FIGURES:
        path = PROJECT_ROOT / relative_path
        if path.exists():
            try:
                st.image(str(path), caption=caption)
            except Exception:  # noqa: BLE001 - 图表显示失败不影响页面其他内容
                st.caption(f"图表文件：{relative_path}（{caption}）")
        else:
            st.caption(f"图表文件缺失：{relative_path}")
