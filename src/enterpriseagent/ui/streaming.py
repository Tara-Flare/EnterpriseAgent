"""Streamlit SSE 事件的中文进度描述与状态跟踪（纯逻辑，不直接渲染）。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

ROUTE_LABELS = {
    "knowledge": "知识问答",
    "single": "单步业务查询",
    "agentic": "复杂任务（Agentic）",
}

NODE_LABELS = {
    "route": "请求路由",
    "knowledge": "知识检索",
    "business": "业务查询",
    "respond": "答案生成",
    "decide": "Agent 决策",
    "execute_tools": "工具执行",
}

TOOL_LABELS = {
    "search_knowledge": "知识库检索",
    "get_employee_profile": "员工信息查询",
    "get_leave_balance": "年假余额查询",
    "get_leave_records": "请假记录查询",
    "get_expense_claims": "报销记录查询",
    "get_approval_status": "报销审批状态查询",
}

MODE_LABELS = {
    "efficient": "高效模式",
    "verified": "增强验证模式",
    "agentic": "深度推理模式",
}

STATUS_LABELS = {
    "success": "成功",
    "permission_denied": "权限拒绝",
    "insufficient_evidence": "证据不足",
    "not_found": "未找到记录",
    "clarification_required": "需要澄清",
    "budget_exhausted": "预算耗尽",
    "cancelled": "已取消",
    "deadline_exceeded": "请求超时",
    "partial_evidence": "部分证据",
    "unsupported": "不支持",
    "error": "执行失败",
    "skipped": "已跳过",
    "fallback": "已降级",
    "completed": "已完成",
    "selected": "已选择",
}

VERIFICATION_STATUS_LABELS = {
    "passed": "通过",
    "skipped": "已跳过（不代表通过）",
    "repaired": "依据现有证据修复后通过",
    "blocked": "已阻断",
    "uncertain": "证据不足，无法确认",
    "error": "验证失败",
}

TERMINAL_EVENTS = {"final", "error", "cancelled", "deadline_exceeded"}


def _safe_text(value: Any, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    return value.strip()[:80]


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _status_label(value: Any) -> str:
    text = _safe_text(value, "未知状态")
    return STATUS_LABELS.get(text, "未知状态")


def _verification_label(value: Any) -> str:
    text = _safe_text(value, "未知状态")
    return VERIFICATION_STATUS_LABELS.get(text, "未知状态")


@dataclass
class StreamProgressTracker:
    """仅依据真实 SSE 事件维护进度，不编造未发生的步骤。"""

    events: list[dict[str, Any]] = field(default_factory=list)
    tool_started_counts: dict[str, int] = field(default_factory=dict)
    active_tools: dict[str, list[int]] = field(default_factory=dict)
    retrieval_count: int = 0
    active_retrievals: list[int] = field(default_factory=list)
    rerank_count: int = 0
    active_reranks: list[int] = field(default_factory=list)
    terminal_event: str | None = None
    final_payload: dict[str, Any] | None = None
    final_status: str | None = None
    error_message: str | None = None

    @property
    def terminal_received(self) -> bool:
        return self.terminal_event is not None

    @property
    def latest_description(self) -> str:
        if self.events:
            return str(self.events[-1]["description"])
        return "正在处理请求..."

    def apply(self, frame: Mapping[str, Any]) -> str | None:
        """处理一个解析后的 SSE 帧，返回中文进度描述（无描述时返回 None）。"""

        if not isinstance(frame, Mapping):
            return None
        event_name = _safe_text(frame.get("event"), "")
        data = frame.get("data")
        data_map = data if isinstance(data, Mapping) else {}
        event_type = _safe_text(data_map.get("event_type"), event_name)
        payload = data_map.get("payload")
        payload_map = payload if isinstance(payload, Mapping) else {}
        if not event_type:
            return None

        description = self._describe(event_type, payload_map)
        if description is not None:
            sequence = _safe_int(data_map.get("sequence"))
            elapsed = data_map.get("elapsed_ms")
            elapsed_value = (
                round(float(elapsed), 1)
                if isinstance(elapsed, (int, float))
                and not isinstance(elapsed, bool)
                and math.isfinite(float(elapsed))
                else None
            )
            self.events.append(
                {
                    "sequence": sequence,
                    "event_type": event_type,
                    "description": description,
                    "elapsed_ms": elapsed_value,
                }
            )

        if event_type == "final":
            self.terminal_event = "final"
            self._record_final(payload_map)
        elif event_type in {"error", "cancelled", "deadline_exceeded"}:
            self.terminal_event = event_type
            self.error_message = self.terminal_message(event_type)
        return description

    def _record_final(self, payload: Mapping[str, Any]) -> None:
        status = payload.get("status")
        answer = payload.get("answer")
        if not isinstance(status, str) or not isinstance(answer, str):
            self.final_payload = None
            self.final_status = None
            self.error_message = "流式最终结果格式异常，未保存回答。"
            return
        self.final_payload = dict(payload)
        self.final_status = status

    @staticmethod
    def terminal_message(event_type: str) -> str:
        if event_type == "cancelled":
            return "请求已取消，未生成最终回答。"
        if event_type == "deadline_exceeded":
            return "请求处理超时，未生成最终回答。"
        return "请求执行失败，请稍后重试。"

    def _describe(self, event_type: str, payload: Mapping[str, Any]) -> str | None:
        if event_type == "started":
            mode = _safe_text(payload.get("mode"), "")
            if mode:
                return f"开始处理请求（{MODE_LABELS.get(mode, '当前模式')}）"
            return "开始处理请求..."
        if event_type == "route_started":
            return "正在判断请求类型..."
        if event_type == "route_finished":
            route = _safe_text(payload.get("route"), "")
            label = ROUTE_LABELS.get(route, "其他路由")
            status = payload.get("status")
            if status in {"error", "cancelled", "deadline_exceeded"}:
                return f"请求路由未完成（{_status_label(status)}）"
            fallback = payload.get("fallback") is True
            suffix = "（已降级）" if fallback else ""
            return f"请求路由完成：{label}{suffix}"
        if event_type == "node_started":
            node = _safe_text(payload.get("node"), "")
            return f"开始执行：{NODE_LABELS.get(node, '执行节点')}"
        if event_type == "node_finished":
            node = _safe_text(payload.get("node"), "")
            status = payload.get("status")
            return f"完成：{NODE_LABELS.get(node, '执行节点')}（{_status_label(status)}）"
        if event_type == "tool_started":
            tool_name = _safe_text(payload.get("tool_name"), "")
            label = TOOL_LABELS.get(tool_name, "业务工具")
            count = self.tool_started_counts.get(tool_name, 0) + 1
            self.tool_started_counts[tool_name] = count
            self.active_tools.setdefault(tool_name, []).append(count)
            return f"开始调用工具：{label}（第 {count} 次）"
        if event_type == "tool_finished":
            tool_name = _safe_text(payload.get("tool_name"), "")
            label = TOOL_LABELS.get(tool_name, "业务工具")
            status = _status_label(payload.get("status"))
            active = self.active_tools.get(tool_name, [])
            occurrence = active.pop() if active else None
            prefix = f"第 {occurrence} 次，" if occurrence is not None else ""
            return f"工具完成：{label}（{prefix}{status}）"
        if event_type == "retrieval_started":
            self.retrieval_count += 1
            self.active_retrievals.append(self.retrieval_count)
            return f"开始知识检索（第 {self.retrieval_count} 次）"
        if event_type == "retrieval_finished":
            occurrence = (
                self.active_retrievals.pop()
                if self.active_retrievals
                else self.retrieval_count or None
            )
            status = _status_label(payload.get("status"))
            returned = _safe_int(payload.get("returned_count"))
            count_text = f"，返回 {returned} 条" if returned is not None else ""
            rerank = _safe_text(payload.get("rerank_status"), "")
            rerank_text = (
                f"，重排：{_status_label(rerank)}"
                if rerank and rerank not in {"disabled", "not_used"}
                else ""
            )
            occurrence_text = f"第 {occurrence} 次，" if occurrence else ""
            return f"知识检索完成（{occurrence_text}{status}{count_text}{rerank_text}）"
        if event_type == "rerank_started":
            self.rerank_count += 1
            self.active_reranks.append(self.rerank_count)
            candidates = _safe_int(payload.get("candidate_count"))
            candidate_text = f"，候选 {candidates} 条" if candidates is not None else ""
            return f"开始重排检索结果（第 {self.rerank_count} 次{candidate_text}）"
        if event_type == "rerank_finished":
            occurrence = (
                self.active_reranks.pop()
                if self.active_reranks
                else self.rerank_count or None
            )
            status = _status_label(payload.get("status"))
            occurrence_text = f"第 {occurrence} 次，" if occurrence else ""
            return f"重排完成（{occurrence_text}{status}）"
        if event_type == "answer_started":
            return "正在生成最终答案..."
        if event_type == "verification_started":
            return "正在验证答案与证据..."
        if event_type == "verification_finished":
            status = payload.get("status")
            return f"答案验证完成：{_verification_label(status)}"
        if event_type == "final":
            return "处理完成"
        if event_type == "error":
            return "处理失败"
        if event_type == "cancelled":
            return "请求已取消"
        if event_type == "deadline_exceeded":
            return "请求处理超时"
        return None

    def detail_markdown(self) -> str:
        """折叠区域使用的受控事件摘要，不展示原始 JSON/payload。"""

        if not self.events:
            return "暂无执行事件"
        rows = [
            "| 序号 | 阶段 | 说明 | 耗时(ms) |",
            "|---:|---|---|---:|",
        ]
        for item in self.events:
            sequence = item.get("sequence")
            sequence_text = str(sequence) if isinstance(sequence, int) else "-"
            description = str(item.get("description", "")).replace("|", "\\|")
            elapsed = item.get("elapsed_ms")
            elapsed_text = (
                f"{elapsed:,.1f}" if isinstance(elapsed, (int, float)) else "-"
            )
            event_type = str(item.get("event_type", ""))
            rows.append(
                f"| {sequence_text} | {event_type} | {description} | {elapsed_text} |"
            )
        return "\n".join(rows)
