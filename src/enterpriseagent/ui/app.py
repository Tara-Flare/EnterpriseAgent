"""Streamlit 企业智能助手前端（仅通过 HTTP 调用 FastAPI 服务）。"""

from __future__ import annotations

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
    render_chat_messages,
    render_experiments,
    render_notice,
)

DEFAULT_MODE = "efficient"
MAX_QUESTION_LENGTH = 2000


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


def _clear_auth_state() -> None:
    st.session_state["api_token"] = ""
    st.session_state["user"] = None
    st.session_state["modes"] = []
    st.session_state["mode"] = DEFAULT_MODE
    st.session_state["session_id"] = None
    st.session_state["session_mode"] = None
    st.session_state["chat_messages"] = []
    st.session_state["request_pending"] = False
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


def handle_login(client: ApiClient, token: str) -> None:
    cleaned = (token or "").strip()
    if not cleaned:
        _set_notice("error", "请输入 Bearer 凭证")
        return
    try:
        user = client.me(cleaned)
        modes_payload = client.modes(cleaned)
    except ApiAuthenticationError:
        old_session = st.session_state.get("session_id")
        old_token = st.session_state.get("api_token") or ""
        _safe_delete_session(client, old_session, old_token)
        _clear_auth_state()
        _set_notice("error", "认证失败，请检查 Bearer 凭证后重试")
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
    if "mode_widget" not in st.session_state or st.session_state.get("mode_widget") not in names:
        st.session_state["mode_widget"] = current_mode
    _set_notice("success", f"已登录：{user.get('employee_id', '')}")


def handle_logout(client: ApiClient) -> None:
    session_id = st.session_state.get("session_id")
    token = st.session_state.get("api_token") or ""
    _safe_delete_session(client, session_id, token)
    _clear_auth_state()
    _set_notice("info", "已退出登录")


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
        _set_notice("error", "新建会话失败，请稍后重试")
        return
    st.session_state["session_id"] = created.get("session_id")
    st.session_state["session_mode"] = created.get("mode") or st.session_state["mode"]
    _set_notice("success", "已新建对话")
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
    _set_notice("success", "已切换执行模式并创建新会话")


def handle_send(client: ApiClient, question: str) -> None:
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
    try:
        session_id = st.session_state.get("session_id")
        if not session_id:
            with st.spinner("正在创建会话..."):
                created = client.create_session(st.session_state["mode"], token)
            session_id = created.get("session_id")
            st.session_state["session_id"] = session_id
            st.session_state["session_mode"] = created.get("mode") or st.session_state["mode"]
        with st.spinner("正在请求企业助手，请稍候..."):
            response = client.send_message(session_id, cleaned, token)
    except ApiAuthenticationError:
        _clear_auth_state()
        _set_notice("error", "认证已失效，请重新登录")
        st.rerun()
        return
    except (ApiNotFoundError, ApiAccessDeniedError):
        _clear_local_conversation()
        _set_notice("error", "会话已过期或无权访问，请点击“新建对话”重新开始")
        st.rerun()
        return
    except ApiTimeoutError:
        _set_notice("error", "请求超时，未自动重复提交；请确认当前会话状态后手动重试")
        st.rerun()
        return
    except ApiClientError:
        _set_notice("error", "请求失败，服务暂时不可用或参数异常，请稍后重试")
        st.rerun()
        return
    finally:
        st.session_state["request_pending"] = False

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


def _sidebar(client: ApiClient) -> None:
    with st.sidebar:
        st.markdown("### EnterpriseAgent 演示")
        st.caption("企业制度知识库 + 受控业务数据问答")
        st.markdown("#### API 连接状态")
        try:
            health = client.health()
            if health.get("status") == "ok":
                st.success("API 已连接")
            else:
                st.warning("API 状态异常")
        except ApiClientError:
            st.error("API 不可用")
        st.caption(f"地址：{client.base_url}")

        st.markdown("#### 演示身份")
        st.text_input(
            "Bearer 凭证",
            type="password",
            key="token_input",
            placeholder="请输入服务端配置的演示 token",
        )
        if st.button("登录 / 切换身份", key="login_button", use_container_width=True):
            handle_login(client, st.session_state.get("token_input", ""))
            st.rerun()

        user = st.session_state.get("user")
        if user:
            st.markdown(f"**员工编号**：{user.get('employee_id', '')}")
            st.markdown(f"**角色**：{user.get('role', '')}")
            st.markdown(f"**部门**：{user.get('department') or '—'}")

        names = _mode_names()
        if "mode_widget" not in st.session_state or st.session_state.get("mode_widget") not in names:
            st.session_state["mode_widget"] = st.session_state.get("mode") or names[0]

        def _mode_format(name: str) -> str:
            info = _mode_info(name) if st.session_state.get("modes") else {}
            if name == "efficient":
                return "高效模式（efficient）"
            if name == "verified":
                return "增强验证模式（verified）"
            if name == "agentic":
                return "原始 Agentic（agentic）"
            return str(info.get("label") or name)

        selected_mode = st.selectbox(
            "执行模式",
            options=names,
            key="mode_widget",
            format_func=_mode_format,
        )
        info = _mode_info(selected_mode)
        if info.get("description"):
            st.caption(str(info["description"]))
        else:
            default_desc = {
                "efficient": "自适应路由，适合日常问答与业务查询。",
                "verified": "增加证据验证和其他优化，资源开销较高，不保证答案准确率更高。",
                "agentic": "原始 Agentic 执行链路，便于技术展示。",
            }
            st.caption(default_desc.get(selected_mode, ""))
        if selected_mode != st.session_state.get("mode"):
            handle_mode_change(client, selected_mode)
            st.rerun()

        with st.expander("模式特点说明", expanded=False):
            modes = st.session_state.get("modes") or []
            if modes:
                for item in modes:
                    st.markdown(
                        f"**{item.get('label', item.get('name', ''))}（{item.get('name', '')}）**："
                        f"{item.get('description', '')}",
                        unsafe_allow_html=False,
                    )
            else:
                st.markdown(
                    "- **高效模式（efficient）**：自适应路由，适合日常问答与业务查询。\n"
                    "- **增强验证模式（verified）**：增加证据验证和其他优化，资源开销较高，不保证答案准确率更高。\n"
                    "- **原始 Agentic（agentic）**：原始 Agentic 执行链路，便于技术展示。",
                    unsafe_allow_html=False,
                )

        col_new, col_logout = st.columns(2)
        with col_new:
            if st.button("新建对话", key="new_conversation_button", use_container_width=True):
                handle_new_conversation(client)
                st.rerun()
        with col_logout:
            if st.button("退出登录", key="logout_button", use_container_width=True):
                handle_logout(client)
                st.rerun()

        st.divider()
        st.caption(
            "仅通过 HTTP 调用 FastAPI 服务；演示级 Bearer 认证非生产级。"
            "会话保存在服务进程内，重启后需重新创建。"
        )


def main() -> None:
    st.set_page_config(page_title="EnterpriseAgent 企业智能助手", layout="wide")
    _init_state()
    _prepare_widget_state()
    client = ApiClient(default_api_base_url())
    render_notice(st.session_state.pop("notice", None))
    _sidebar(client)

    st.title("EnterpriseAgent 企业智能助手")
    st.caption("制度知识库问答、本人业务数据查询与受控审批推理（当前阶段演示）")
    tab_chat, tab_results = st.tabs(["对话", "实验结果"])

    with tab_chat:
        user = st.session_state.get("user")
        if not user:
            st.info("请在左侧输入服务端配置的演示 Bearer 凭证并登录。")
        else:
            session_id = st.session_state.get("session_id")
            st.caption(
                f"当前会话：{session_id or '尚未创建（发送消息时自动创建）'} | "
                f"模式：{st.session_state.get('mode', DEFAULT_MODE)}"
            )
            messages = st.session_state.get("chat_messages") or []
            if not messages:
                st.info("暂无对话，请输入问题开始。")
            render_chat_messages(messages)

        with st.form("ask_form", clear_on_submit=False):
            question = st.text_area(
                "请输入问题",
                key="question_input",
                height=100,
                max_chars=MAX_QUESTION_LENGTH,
                placeholder="例如：查询我的2026年年假余额",
                disabled=not user or bool(st.session_state.get("request_pending")),
            )
            submitted = st.form_submit_button(
                "发送",
                key="send_button",
                disabled=not user or bool(st.session_state.get("request_pending")),
            )
        if submitted:
            handle_send(client, question)

    with tab_results:
        render_experiments()


if __name__ == "__main__":
    main()
