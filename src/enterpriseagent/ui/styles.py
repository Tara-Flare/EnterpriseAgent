"""Streamlit 展示层视觉样式（仅静态 CSS，不执行外部脚本）。"""

from __future__ import annotations

import streamlit as st

GLOBAL_CSS = """
<style>
:root {
  --ea-bg: #f5f7fb;
  --ea-surface: #ffffff;
  --ea-border: #e2e8f0;
  --ea-border-strong: #cbd5e1;
  --ea-text: #0f172a;
  --ea-muted: #64748b;
  --ea-primary: #2563eb;
  --ea-primary-soft: #eff6ff;
  --ea-success: #15803d;
  --ea-success-soft: #f0fdf4;
  --ea-warning: #b45309;
  --ea-warning-soft: #fffbeb;
  --ea-danger: #b91c1c;
  --ea-danger-soft: #fef2f2;
}

.stApp {
  background: var(--ea-bg);
  color: var(--ea-text);
  font-family: "Inter", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC",
    "Droid Sans Fallback", sans-serif;
}

header[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
  display: none !important;
}

[data-testid="stMainBlockContainer"] {
  max-width: 980px;
  margin: 0 auto;
  padding: 1.5rem 2rem 4.5rem;
}

[data-testid="stSidebar"] {
  background: var(--ea-surface);
  border-right: 1px solid var(--ea-border);
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 0.75rem;
}

[data-testid="stSidebar"] .block-container {
  padding-top: 0.5rem;
}

/* Brand & identity */
.ea-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.25rem 0 0.9rem;
  border-bottom: 1px solid var(--ea-border);
  margin-bottom: 0.9rem;
}

.ea-logo {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.95rem;
  letter-spacing: 0.02em;
  color: #ffffff;
  background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
  box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}

.ea-brand-name {
  font-size: 1rem;
  font-weight: 700;
  color: var(--ea-text);
  line-height: 1.25;
}

.ea-brand-sub {
  font-size: 0.78rem;
  color: var(--ea-muted);
  line-height: 1.3;
}

.ea-identity {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.75rem 0.85rem;
  border: 1px solid var(--ea-border);
  border-radius: 12px;
  background: #f8fafc;
  margin-bottom: 0.75rem;
}

.ea-avatar {
  width: 34px;
  height: 34px;
  border-radius: 999px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.82rem;
  font-weight: 700;
  color: var(--ea-primary);
  background: var(--ea-primary-soft);
  border: 1px solid #dbeafe;
  flex: 0 0 auto;
}

.ea-identity-name {
  font-weight: 650;
  font-size: 0.92rem;
  color: var(--ea-text);
  line-height: 1.3;
}

.ea-identity-meta {
  font-size: 0.78rem;
  color: var(--ea-muted);
  line-height: 1.35;
}

.ea-sidebar-label {
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--ea-muted);
  text-transform: uppercase;
  margin: 0.85rem 0 0.35rem;
}

/* Main header */
.ea-page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.25rem 0 1.1rem;
  border-bottom: 1px solid var(--ea-border);
  margin-bottom: 1.2rem;
}

.ea-page-head h1 {
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--ea-text);
  margin: 0;
  padding: 0;
  line-height: 1.3;
}

.ea-page-head p {
  margin: 0.3rem 0 0;
  font-size: 0.88rem;
  color: var(--ea-muted);
}

.ea-page-tag {
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--ea-primary);
  background: var(--ea-primary-soft);
  border: 1px solid #dbeafe;
  border-radius: 999px;
  padding: 0.22rem 0.65rem;
  white-space: nowrap;
}

/* Welcome / empty states */
.ea-welcome {
  border: 1px solid var(--ea-border);
  background: var(--ea-surface);
  border-radius: 16px;
  padding: 1.6rem 1.8rem;
  margin: 0.6rem 0 1rem;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}

.ea-welcome h2 {
  font-size: 1.15rem;
  font-weight: 650;
  color: var(--ea-text);
  margin: 0 0 0.4rem;
  padding: 0;
}

.ea-welcome p {
  font-size: 0.9rem;
  color: var(--ea-muted);
  margin: 0;
  line-height: 1.7;
}

.ea-examples {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 1rem;
}

.ea-example {
  font-size: 0.82rem;
  color: #334155;
  background: #f8fafc;
  border: 1px solid var(--ea-border);
  border-radius: 999px;
  padding: 0.28rem 0.72rem;
}

/* Chat area */
[data-testid="stChatMessage"] {
  background: var(--ea-surface);
  border: 1px solid var(--ea-border);
  border-radius: 16px;
  padding: 0.85rem 1.05rem;
  margin-bottom: 0.7rem;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--ea-primary-soft);
  border-color: #dbeafe;
  margin-left: 10%;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
  font-size: 0.95rem;
  line-height: 1.75;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h4 {
  margin-top: 0.9rem;
  margin-bottom: 0.45rem;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
  padding-left: 1.35rem;
}

/* Compact answer meta */
.ea-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  margin: 0.35rem 0 0.65rem;
  font-size: 0.78rem;
  color: var(--ea-muted);
}

.ea-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  border-radius: 999px;
  padding: 0.14rem 0.55rem;
  font-size: 0.75rem;
  font-weight: 600;
  border: 1px solid transparent;
}

.ea-pill-ok {
  color: var(--ea-success);
  background: var(--ea-success-soft);
  border-color: #bbf7d0;
}

.ea-pill-warn {
  color: var(--ea-warning);
  background: var(--ea-warning-soft);
  border-color: #fde68a;
}

.ea-pill-err {
  color: var(--ea-danger);
  background: var(--ea-danger-soft);
  border-color: #fecaca;
}

.ea-pill-info {
  color: var(--ea-primary);
  background: var(--ea-primary-soft);
  border-color: #dbeafe;
}

.ea-meta-item {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  padding: 0.1rem 0.1rem;
}

.ea-meta-dot {
  width: 3px;
  height: 3px;
  border-radius: 999px;
  background: #cbd5e1;
  display: inline-block;
}

/* Citations */
.ea-section-title {
  font-size: 0.82rem;
  font-weight: 650;
  color: #475569;
  margin: 0.9rem 0 0.45rem;
  display: flex;
  align-items: center;
  gap: 0.4rem;
}

.ea-count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 18px;
  height: 18px;
  padding: 0 5px;
  border-radius: 999px;
  background: #e2e8f0;
  color: #475569;
  font-size: 0.7rem;
  font-weight: 600;
}

.ea-cite-title {
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--ea-text);
  line-height: 1.45;
}

.ea-cite-label {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 26px;
  padding: 0.05rem 0.4rem;
  margin-right: 0.35rem;
  border-radius: 6px;
  background: var(--ea-primary-soft);
  color: var(--ea-primary);
  font-size: 0.74rem;
  font-weight: 700;
  border: 1px solid #dbeafe;
}

.ea-cite-meta {
  font-size: 0.78rem;
  color: var(--ea-muted);
  line-height: 1.55;
  margin-top: 0.2rem;
}

.ea-preview-head {
  font-size: 0.92rem;
  font-weight: 650;
  color: var(--ea-text);
  margin-bottom: 0.2rem;
}

.ea-hl-label {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  color: #92400e;
  background: #fef3c7;
  border: 1px solid #fde68a;
  border-radius: 999px;
  padding: 0.08rem 0.5rem;
  margin: 0.45rem 0 0.15rem;
}

.ea-code-location {
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  font-size: 0.76rem;
  color: #475569;
  background: #f1f5f9;
  border-radius: 6px;
  padding: 0.12rem 0.4rem;
}

[data-testid="stMarkdownContainer"] blockquote {
  margin: 0.35rem 0;
  padding: 0.55rem 0.85rem;
  border-left: 3px solid #f59e0b;
  background: #fffbeb;
  border-radius: 0 8px 8px 0;
  color: #1e293b;
}

[data-testid="stMarkdownContainer"] blockquote p {
  margin: 0.2rem 0;
}

/* XLSX preview table */
.ea-table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--ea-border);
  border-radius: 10px;
  margin: 0.45rem 0 0.6rem;
}

.ea-data-table {
  border-collapse: collapse;
  width: 100%;
  font-size: 0.82rem;
  background: #ffffff;
}

.ea-data-table th,
.ea-data-table td {
  border: 1px solid #e8edf5;
  padding: 0.38rem 0.55rem;
  text-align: left;
  white-space: nowrap;
  color: #1e293b;
}

.ea-data-table thead th {
  background: #f1f5f9;
  color: #475569;
  font-weight: 600;
  position: sticky;
  top: 0;
}

.ea-data-table tbody th {
  background: #f8fafc;
  color: #64748b;
  font-weight: 500;
  text-align: center;
}

.ea-data-table .ea-cell-hl {
  background: #fef3c7;
  color: #78350f;
  font-weight: 650;
}

.ea-data-table .ea-cell-dim {
  background: #f8fafc;
}

/* Bordered containers (citation & preview cards) */
[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 14px;
  border-color: var(--ea-border);
  background: var(--ea-surface);
}

/* Expanders (technical details folded by default) */
[data-testid="stExpander"] {
  border: 1px solid var(--ea-border);
  border-radius: 12px;
  background: var(--ea-surface);
  margin-bottom: 0.45rem;
}

[data-testid="stExpander"] summary {
  font-size: 0.83rem;
  font-weight: 550;
  color: #475569;
}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  font-size: 0.84rem;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
  border-radius: 10px;
  font-weight: 600;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

/* Composer */
[data-testid="stForm"] {
  border: 1px solid #dbe3ee;
  border-radius: 16px;
  background: var(--ea-surface);
  padding: 0.7rem 0.8rem 0.55rem;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
  margin-top: 0.6rem;
}

[data-testid="stForm"] textarea {
  border-radius: 10px;
  background: #f8fafc;
  font-size: 0.94rem;
}

[data-testid="stForm"] [data-testid="stTextArea"] label {
  display: none;
}

.ea-disclaimer {
  font-size: 0.74rem;
  color: #94a3b8;
  text-align: center;
  margin-top: 0.45rem;
}

/* Sidebar widgets */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  font-size: 0.76rem;
  color: var(--ea-muted);
}

[data-testid="stSidebar"] hr {
  margin: 0.85rem 0;
  border-color: var(--ea-border);
}

[data-testid="stSidebar"] [data-testid="stExpander"] {
  background: #f8fafc;
}

[data-testid="stSidebar"] [data-testid="stStatusWidget"] {
  display: none;
}

[data-testid="stSpinner"] {
  font-size: 0.85rem;
}
</style>
"""


def inject_global_styles() -> None:
    """注入展示层静态样式。"""

    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
