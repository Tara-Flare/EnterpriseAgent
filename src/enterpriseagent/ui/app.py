"""Streamlit 企业智能助手前端（仅通过 HTTP 调用 FastAPI 服务）。"""

from __future__ import annotations

import html
from contextlib import suppress
from typing import Any

import streamlit as st

from enterpriseagent.ui.api_client import (
    ApiAccessDeniedError,
    ApiAuthenticationError,
    ApiClient,
    ApiClientError,
    ApiNotFoundError,
    ApiTimeoutError,
    default_api_base_url,
)
from enterpriseagent.ui.components import (
    product_status_text,
    render_assistant_response,
    render_chat_messages,
    render_markdown_safe,
    render_notice,
    render_readiness_panel,
    render_welcome_state,
)
from enterpriseagent.ui.streaming import StreamProgressTracker
from enterpriseagent.ui.styles import inject_global_styles

DEFAULT_MODE = "efficient"
MAX_QUESTION_LENGTH = 2000

MODE_DISPLAY_LABELS: dict[str, str] = {
    "efficient": "高效模式",
    "verified": "增强验证模式",
    "agentic": "深度推理模式",
}
MODE_DESCRIPTIONS: dict[str, str] = {
    "efficient": "自动选择高效处理路径，适合日常制度问答与业务数据查询。",
    "verified": "增加证据校验与上下文解析，适合对可靠性要求更高的场景。",
    "agentic": "多轮规划与工具调用，适合复杂分析类问题。",
}
MODE_TECH_DESCRIPTIONS: dict[str, str] = {
    "efficient": "自适应路由，适合日常问答与业务查询。",
    "verified": "增加证据验证与其他优化，资源开销较高。",
    "agentic": "原始 Agentic 执行链路，多轮规划与工具调用。",
}
ROLE_LABELS: dict[str, str] = {
    "employee": "员工",
    "manager": "管理者",
    "hr": "HR",
    "finance": "财务",
    "admin": "管理员",
}
DEPARTMENT_LABELS: dict[str, str] = {
    "hr": "人力资源部",
    "finance": "财务部",
    "it": "信息技术部",
    "product": "产品部",
    "admin": "综合管理部",
    "engineering": "研发部",
    "sales": "销售部",
    "operations": "运营部",
}


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "api_token": "",
        "user": None,
        "modes": [],
        "mode": DEFAULT_MODE,
        "session_id": None,
        "session_mode": None,
        "chat_messages": [],
        "notice": None,
        "request_pending": False,
        "readiness": None,
        "citation_preview_state": None,
        "use_streaming": True,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _prepare_widget_state() -> None:
    if st.session_state.pop("reset_auth_widgets", False):
        st.session_state["token_input"] = ""
        st.session_state["mode_widget"] = DEFAULT_MODE
    if st.session_state.pop("clear_question_input", False):
        st.session_state["question_input"] = ""


def _set_notice(kind: str, message: str) -> None:
    st.session_state["notice"] = {"type": kind, "message": message}


def _safe_delete_session(client: ApiClient, session_id: str | None, token: str) -> None:
    if not session_id or not token:
        return
    try:
        client.delete_session(session_id, token)
    except Exception:  # noqa: BLE001 - 清理旧会话尽力而为，不覆盖主流程错误
        return


def _clear_local_conversation() -> None:
    st.session_state["session_id"] = None
    st.session_state["session_mode"] = None
    st.session_state["chat_messages"] = []
    st.session_state["citation_preview_state"] = None


def _clear_auth_state() -> None:
    st.session_state["api_token"] = ""
    st.session_state["user"] = None
    st.session_state["modes"] = []
    st.session_state["mode"] = DEFAULT_MODE
    st.session_state["session_id"] = None
    st.session_state["session_mode"] = None
    st.session_state["chat_messages"] = []
    st.session_state["request_pending"] = False
    st.session_state["readiness"] = None
    st.session_state["citation_preview_state"] = None
    st.session_state["reset_auth_widgets"] = True


def _mode_names() -> list[str]:
    modes = st.session_state.get("modes") or []
    names = [str(item.get("name")) for item in modes if item.get("name")]
    return names or [DEFAULT_MODE]


def _mode_info(name: str) -> dict[str, Any]:
    for item in st.session_state.get("modes") or []:
        if item.get("name") == name:
            return item
    return {}


def _mode_label(name: str) -> str:
    info = _mode_info(name)
    return str(info.get("label") or MODE_DISPLAY_LABELS.get(name) or name)


def _mode_description(name: str) -> str:
    return MODE_DESCRIPTIONS.get(
        name,
        str(_mode_info(name).get("description") or ""),
    )


def _role_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "—"
    return ROLE_LABELS.get(text, text)


def _department_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "—"
    return DEPARTMENT_LABELS.get(text, text)


def handle_login(client: ApiClient, token: str) -> None:
    cleaned = (token or "").strip()
    if not cleaned:
        _set_notice("error", "请输入访问令牌")
        return
    try:
        user = client.me(cleaned)
        modes_payload = client.modes(cleaned)
    except ApiAuthenticationError:
        old_session = st.session_state.get("session_id")
        old_token = st.session_state.get("api_token") or ""
        _safe_delete_session(client, old_session, old_token)
        _clear_auth_state()
        _set_notice("error", "认证失败，请检查访问令牌后重试")
        return
    except ApiClientError:
        _set_notice("error", "无法完成登录，请稍后重试")
        return

    old_user = st.session_state.get("user")
    old_token = st.session_state.get("api_token") or ""
    old_session = st.session_state.get("session_id")
    if old_user is not None and (
        old_user.get("employee_id") != user.get("employee_id")
        or old_token != cleaned
    ):
        _safe_delete_session(client, old_session, old_token)
        _clear_local_conversation()

    modes = modes_payload.get("modes") or []
    names = [str(item.get("name")) for item in modes if item.get("name")]
    default_mode = str(modes_payload.get("default") or DEFAULT_MODE)
    if default_mode not in names:
        default_mode = names[0] if names else DEFAULT_MODE
    current_mode = st.session_state.get("mode") or default_mode
    if names and current_mode not in names:
        current_mode = default_mode
    st.session_state["api_token"] = cleaned
    st.session_state["user"] = user
    st.session_state["modes"] = modes
    st.session_state["mode"] = current_mode
    st.session_state["readiness"] = None
    if "mode_widget" not in st.session_state or st.session_state.get("mode_widget") not in names:
        st.session_state["mode_widget"] = current_mode
    _set_notice("success", f"登录成功：{user.get('employee_id', '')}")


def handle_logout(client: ApiClient) -> None:
    session_id = st.session_state.get("session_id")
    token = st.session_state.get("api_token") or ""
    _safe_delete_session(client, session_id, token)
    _clear_auth_state()
    _set_notice("info", "已退出登录")


def handle_refresh_readiness(client: ApiClient) -> None:
    """仅在用户手动点击时执行只读依赖检查，不在普通 rerun 重复探测。"""

    token = st.session_state.get("api_token") or ""
    if not st.session_state.get("user") or not token:
        _set_notice("warning", "请先登录")
        return
    try:
        payload = client.readiness(token)
    except ApiAuthenticationError:
        _clear_auth_state()
        _set_notice("error", "认证已失效，请重新登录")
        return
    except ApiClientError:
        st.session_state["readiness"] = {
            "api": "unavailable",
            "mysql": "unchecked",
            "qdrant": "unchecked",
            "llm_configuration": "unchecked",
            "overall": "unavailable",
        }
        return
    st.session_state["readiness"] = payload


def handle_new_conversation(client: ApiClient) -> None:
    if not st.session_state.get("user") or not st.session_state.get("api_token"):
        _set_notice("warning", "请先登录")
        return
    old_session = st.session_state.get("session_id")
    token = st.session_state.get("api_token") or ""
    _safe_delete_session(client, old_session, token)
    _clear_local_conversation()
    st.session_state["clear_question_input"] = True
    try:
        created = client.create_session(st.session_state["mode"], token)
    except ApiAuthenticationError:
        _clear_auth_state()
        _set_notice("error", "认证已失效，请重新登录")
        return
    except ApiClientError:
        _set_notice("error", "新建对话失败，请稍后重试")
        return
    st.session_state["session_id"] = created.get("session_id")
    st.session_state["session_mode"] = created.get("mode") or st.session_state["mode"]
    _set_notice("info", "已开始新对话")
    st.rerun()


def handle_mode_change(client: ApiClient, selected_mode: str) -> None:
    if selected_mode == st.session_state.get("mode"):
        return
    old_session = st.session_state.get("session_id")
    token = st.session_state.get("api_token") or ""
    st.session_state["mode"] = selected_mode
    if not st.session_state.get("user") or not token:
        _clear_local_conversation()
        return
    _safe_delete_session(client, old_session, token)
    _clear_local_conversation()
    st.session_state["clear_question_input"] = True
    try:
        created = client.create_session(selected_mode, token)
    except ApiAuthenticationError:
        _clear_auth_state()
        _set_notice("error", "认证已失效，请重新登录")
        return
    except ApiClientError:
        _set_notice("error", "切换模式后新建会话失败，请稍后重试")
        return
    st.session_state["session_id"] = created.get("session_id")
    st.session_state["session_mode"] = created.get("mode") or selected_mode
    _set_notice("info", "已切换对话模式并开启新对话")


def _supports_streaming(client: ApiClient) -> bool:
    return callable(getattr(client, "stream_message", None)) or callable(
        getattr(client, "stream_chat", None)
    )


def _make_citation_preview_loader(client: ApiClient, token: str) -> Any:
    preview = getattr(client, "citation_preview", None)
    if not callable(preview) or not token:
        return None

    def load(citation_id: str) -> dict[str, Any]:
        return preview(citation_id, token)

    return load


def _stream_iterator(
    client: ApiClient,
    session_id: str | None,
    question: str,
    token: str,
) -> Any:
    stream_message = getattr(client, "stream_message", None)
    if callable(stream_message) and session_id:
        return stream_message(session_id, question, token)
    stream_chat = getattr(client, "stream_chat", None)
    if callable(stream_chat):
        return stream_chat(
            question,
            st.session_state.get("mode", DEFAULT_MODE),
            token,
        )
    return None


def _stream_and_render(
    client: ApiClient,
    session_id: str | None,
    question: str,
    token: str,
    *,
    citation_preview_loader: Any | None = None,
    live_container: Any | None = None,
) -> dict[str, Any] | None:
    """通过 SSE 实时展示进度，返回最终脱敏响应；失败/无终止事件返回 None。"""

    target = live_container if live_container is not None else st.container()
    with target:
        with st.chat_message("user"):
            render_markdown_safe(question)
        with st.chat_message("assistant"):
            status = st.status("正在处理请求...", expanded=False)
            final_placeholder = st.empty()
            tracker = StreamProgressTracker()
            stream = None
            payload_to_render: dict[str, Any] | None = None
            try:
                stream = _stream_iterator(client, session_id, question, token)
                if stream is None:
                    _set_notice("error", "当前客户端不支持流式响应，请改用非流式模式。")
                    return None
                with status:
                    detail_placeholder = st.empty()
                    for frame in stream:
                        tracker.apply(frame)
                        if tracker.events:
                            detail_placeholder.markdown(
                                tracker.detail_markdown(),
                                unsafe_allow_html=False,
                            )
                        status.update(
                            label=tracker.latest_description,
                            state="running",
                            expanded=False,
                        )
                        if tracker.terminal_received:
                            break

                    if tracker.terminal_event == "final":
                        if tracker.final_payload is None:
                            message = (
                                tracker.error_message
                                or "流式最终结果格式异常，未保存回答。"
                            )
                            status.update(
                                label="处理失败",
                                state="error",
                                expanded=False,
                            )
                            detail_placeholder.markdown(
                                f"**{message}**",
                                unsafe_allow_html=False,
                            )
                            _set_notice("error", message)
                            return None
                        final_status = tracker.final_status
                        status.update(
                            label=f"处理完成：{product_status_text(final_status)}",
                            state=(
                                "complete"
                                if final_status
                                in {
                                    "success",
                                    "insufficient_evidence",
                                    "clarification_required",
                                }
                                else "error"
                            ),
                            expanded=False,
                        )
                        payload_to_render = tracker.final_payload
                    elif tracker.terminal_event in {
                        "error",
                        "cancelled",
                        "deadline_exceeded",
                    }:
                        message = (
                            tracker.error_message
                            or tracker.terminal_message(tracker.terminal_event)
                        )
                        status.update(
                            label="处理未完成",
                            state="error",
                            expanded=False,
                        )
                        detail_placeholder.markdown(
                            f"**{message}**",
                            unsafe_allow_html=False,
                        )
                        _set_notice(
                            "warning"
                            if tracker.terminal_event == "cancelled"
                            else "error",
                            message,
                        )
                        return None
                    else:
                        message = "流式响应提前中断，未收到终止事件；请手动重试。"
                        status.update(label="连接中断", state="error", expanded=False)
                        detail_placeholder.markdown(
                            f"**{message}**",
                            unsafe_allow_html=False,
                        )
                        _set_notice("error", message)
                        return None
                if payload_to_render is not None:
                    with final_placeholder.container():
                        render_assistant_response(
                            payload_to_render,
                            citation_preview_loader=citation_preview_loader,
                            message_scope="stream-final",
                        )
                    return payload_to_render
                return None
            finally:
                close = getattr(stream, "close", None) if stream is not None else None
                if callable(close):
                    with suppress(Exception):
                        close()


def handle_send(
    client: ApiClient,
    question: str,
    *,
    live_container: Any | None = None,
) -> None:
    cleaned = (question or "").strip()
    if not cleaned:
        _set_notice("warning", "请输入问题")
        st.rerun()
        return
    if len(cleaned) > MAX_QUESTION_LENGTH:
        _set_notice("error", f"问题长度不能超过 {MAX_QUESTION_LENGTH} 个字符")
        st.rerun()
        return
    token = st.session_state.get("api_token") or ""
    if not st.session_state.get("user") or not token:
        _set_notice("error", "请先登录")
        st.rerun()
        return
    if st.session_state.get("request_pending"):
        _set_notice("warning", "上一请求仍在处理，请稍候")
        st.rerun()
        return

    st.session_state["request_pending"] = True
    response: dict[str, Any] | None = None
    citation_preview_loader = _make_citation_preview_loader(client, token)
    try:
        session_id = st.session_state.get("session_id")
        use_streaming_mode = bool(
            st.session_state.get("use_streaming", True)
        ) and _supports_streaming(client)
        stream_message_available = callable(
            getattr(client, "stream_message", None)
        )
        if use_streaming_mode:
            if stream_message_available and not session_id:
                with st.spinner("正在创建对话..."):
                    created = client.create_session(
                        st.session_state["mode"],
                        token,
                    )
                session_id = created.get("session_id")
                st.session_state["session_id"] = session_id
                st.session_state["session_mode"] = (
                    created.get("mode") or st.session_state["mode"]
                )
            response = _stream_and_render(
                client,
                session_id if stream_message_available else None,
                cleaned,
                token,
                citation_preview_loader=citation_preview_loader,
                live_container=live_container,
            )
        else:
            if not session_id:
                with st.spinner("正在创建对话..."):
                    created = client.create_session(
                        st.session_state["mode"],
                        token,
                    )
                session_id = created.get("session_id")
                st.session_state["session_id"] = session_id
                st.session_state["session_mode"] = (
                    created.get("mode") or st.session_state["mode"]
                )
            target = live_container if live_container is not None else st.container()
            with target:
                with st.chat_message("user"):
                    render_markdown_safe(cleaned)
                with (
                    st.chat_message("assistant"),
                    st.spinner("正在生成回答，请稍候..."),
                ):
                    response = client.send_message(session_id, cleaned, token)
    except ApiAuthenticationError:
        _clear_auth_state()
        _set_notice("error", "认证已失效，请重新登录")
    except (ApiNotFoundError, ApiAccessDeniedError):
        _clear_local_conversation()
        _set_notice("error", "会话已过期或无权访问，请点击“新建对话”重新开始")
    except ApiTimeoutError:
        _set_notice("error", "请求超时，未自动重复提交；请确认当前会话状态后手动重试")
    except ApiClientError:
        _set_notice("error", "请求失败，服务暂时不可用或参数异常，请稍后重试")
    finally:
        st.session_state["request_pending"] = False

    if response is None:
        st.rerun()
        return
    st.session_state["chat_messages"].append(
        {"role": "user", "content": cleaned}
    )
    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": str(response.get("answer", "")),
            "response": response,
        }
    )
    st.session_state["clear_question_input"] = True
    st.rerun()


def _brand_html() -> str:
    return (
        '<div class="ea-brand">'
        '<div class="ea-logo">EA</div>'
        "<div>"
        '<div class="ea-brand-name">EnterpriseAgent</div>'
        '<div class="ea-brand-sub">企业智能助手</div>'
        "</div>"
        "</div>"
    )


def _identity_html(user: dict[str, Any]) -> str:
    employee_id = str(user.get("employee_id") or "")
    initial = employee_id[:1] or "E"
    role = _role_label(user.get("role"))
    department = _department_label(user.get("department"))
    meta = " · ".join(part for part in (role, department) if part)
    return (
        '<div class="ea-identity">'
        f'<div class="ea-avatar">{html.escape(initial)}</div>'
        "<div>"
        f'<div class="ea-identity-name">{html.escape(employee_id or "当前用户")}</div>'
        f'<div class="ea-identity-meta">{html.escape(meta or "—")}</div>'
        "</div>"
        "</div>"
    )


def _mode_format(name: str) -> str:
    return MODE_DISPLAY_LABELS.get(name, _mode_label(name))


def _render_technical_config(client: ApiClient) -> None:
    user = st.session_state.get("user") or {}
    try:
        health = client.health()
        if health.get("status") == "ok":
            st.caption("API 状态：已连接")
        else:
            st.caption("API 状态：异常")
    except ApiClientError:
        st.caption("API 状态：不可用")
    st.caption(f"API 地址：{client.base_url}")
    render_readiness_panel(st.session_state.get("readiness"))
    if st.button(
        "刷新就绪状态",
        key="refresh_readiness_button",
        use_container_width=True,
    ):
        handle_refresh_readiness(client)
        st.rerun()
    st.toggle(
        "实时流式响应（SSE）",
        key="use_streaming",
        help="开启后实时展示处理进度；关闭后将等待完整回答再展示。",
    )
    modes = st.session_state.get("modes") or []
    mode_lines: list[str] = []
    for item in modes:
        name = str(item.get("name") or "")
        if not name:
            continue
        label = MODE_DISPLAY_LABELS.get(name, str(item.get("label") or name))
        description = MODE_TECH_DESCRIPTIONS.get(
            name,
            str(item.get("description") or ""),
        )
        mode_lines.append(f"- **{label}（{name}）**：{description}")
    if not mode_lines:
        for name, label in MODE_DISPLAY_LABELS.items():
            description = MODE_TECH_DESCRIPTIONS.get(name, "")
            mode_lines.append(f"- **{label}（{name}）**：{description}")
    st.markdown("**模式说明**", unsafe_allow_html=False)
    st.markdown("\n".join(mode_lines), unsafe_allow_html=False)
    employee_id = str(user.get("employee_id") or "")
    role = str(user.get("role") or "")
    department = str(user.get("department") or "")
    if employee_id:
        st.caption(
            f"账号标识：{employee_id} · {role or '—'} · {department or '—'}"
        )


def _sidebar(client: ApiClient) -> None:
    with st.sidebar:
        st.markdown(_brand_html(), unsafe_allow_html=True)
        user = st.session_state.get("user")
        names = _mode_names()
        if "mode_widget" not in st.session_state or st.session_state.get("mode_widget") not in names:
            st.session_state["mode_widget"] = st.session_state.get("mode") or names[0]

        if not user:
            st.markdown(
                '<div class="ea-sidebar-label">账号登录</div>',
                unsafe_allow_html=True,
            )
            st.text_input(
                "访问令牌",
                type="password",
                key="token_input",
                placeholder="请输入访问令牌",
            )
            if st.button(
                "登录",
                key="login_button",
                type="primary",
                use_container_width=True,
            ):
                handle_login(client, st.session_state.get("token_input", ""))
                st.rerun()
            st.caption("请输入服务管理员分配的访问令牌。")
            return

        st.markdown(_identity_html(user), unsafe_allow_html=True)
        st.markdown(
            '<div class="ea-sidebar-label">对话模式</div>',
            unsafe_allow_html=True,
        )
        selected_mode = st.selectbox(
            "对话模式",
            options=names,
            key="mode_widget",
            format_func=_mode_format,
            label_visibility="collapsed",
        )
        description = _mode_description(selected_mode)
        if description:
            st.caption(description)
        if selected_mode != st.session_state.get("mode"):
            handle_mode_change(client, selected_mode)
            st.rerun()

        col_new, col_logout = st.columns(2)
        with col_new:
            if st.button(
                "新建对话",
                key="new_conversation_button",
                type="primary",
                use_container_width=True,
            ):
                handle_new_conversation(client)
                st.rerun()
        with col_logout:
            if st.button(
                "退出登录",
                key="logout_button",
                use_container_width=True,
            ):
                handle_logout(client)
                st.rerun()

        with st.expander("切换账号", expanded=False):
            st.text_input(
                "访问令牌",
                type="password",
                key="token_input",
                placeholder="请输入访问令牌",
            )
            if st.button(
                "登录",
                key="login_button",
                use_container_width=True,
            ):
                handle_login(client, st.session_state.get("token_input", ""))
                st.rerun()

        with st.expander("服务状态与技术配置", expanded=False):
            _render_technical_config(client)


def _render_page_header() -> None:
    st.markdown(
        '<div class="ea-page-head">'
        "<div>"
        "<h1>企业智能助手</h1>"
        "<p>制度知识库 · 业务数据查询 · 受控智能分析</p>"
        "</div>"
        '<span class="ea-page-tag">企业知识问答</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="EnterpriseAgent 企业智能助手",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()
    _prepare_widget_state()
    inject_global_styles()
    client = ApiClient(default_api_base_url())
    notice = st.session_state.pop("notice", None)
    _sidebar(client)
    _render_page_header()
    render_notice(notice)

    user = st.session_state.get("user")
    if not user:
        st.markdown(
            """
<div class="ea-welcome">
  <h2>欢迎使用企业智能助手</h2>
  <p>请在左侧输入访问令牌并登录，即可开始企业制度问答与授权业务数据查询。</p>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    messages = st.session_state.get("chat_messages") or []
    pending = bool(st.session_state.get("request_pending"))
    empty_slot = st.empty()
    if not messages and not pending:
        with empty_slot.container():
            render_welcome_state()
    preview_token = st.session_state.get("api_token") or ""
    render_chat_messages(
        messages,
        citation_preview_loader=_make_citation_preview_loader(
            client,
            preview_token,
        ),
    )
    live_container = st.container()

    with st.form("ask_form", clear_on_submit=False):
        col_input, col_send = st.columns([6, 1], vertical_alignment="bottom")
        with col_input:
            question = st.text_area(
                "请输入问题",
                key="question_input",
                height=88,
                max_chars=MAX_QUESTION_LENGTH,
                placeholder="输入您的问题，例如：查询我的 2026 年年假余额",
                disabled=pending,
                label_visibility="collapsed",
            )
        with col_send:
            submitted = st.form_submit_button(
                "发送",
                key="send_button",
                use_container_width=True,
                disabled=pending,
            )
    st.markdown(
        '<div class="ea-disclaimer">回答仅基于您的授权范围与可追溯来源，请结合引用原文核对。</div>',
        unsafe_allow_html=True,
    )
    if submitted:
        empty_slot.empty()
        handle_send(client, question, live_container=live_container)


if __name__ == "__main__":
    main()
