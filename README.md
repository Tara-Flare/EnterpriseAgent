# EnterpriseAgent

基于 LangGraph、FastAPI 与 Streamlit 的企业问答助手。它能从制度文档中查规则，通过只读工具查询员工本人的业务记录，并把两类证据合在一起回答问题。

[本地部署](docs/deployment.md) · [演示步骤](docs/demo.md) · [源码](src/enterpriseagent/) · [测试](tests/)

## 北京出差三晚，为什么报销上限从 1,650 元变成了 1,200 元？

上一轮，用户假设自己是 P4，按每晚 550 元计算。接着用户要求改用实际职级。助手调用 `get_employee_profile` 查到演示员工的职级为 P1，再通过 `search_knowledge` 查到北京对应标准为每晚 400 元。因此，三晚的住宿报销上限为 **1,200 元**，实际报销还要看合规费用。

![按实际职级核对住宿上限，回答中标出业务事实和两条制度依据](docs/images/agent.png)

本例使用真实模型、MySQL 和 Qdrant，员工记录与企业制度均为模拟数据。回答中的 B1 对应员工档案，C1 和 C2 分别指向住宿标准与金额计算规则。本次使用高效模式，未启用在线核验。

<details>
<summary>查看另一轮问答中的 PDF 高亮原文</summary>

点击「查看原文预览」可核对《差旅费用管理制度》第 1 页的住宿标准。表中北京一行同时列出了 P1–P3 和 P4–P6 两档。引用编号只在各自回答内有效。

![FIN-001 原文中高亮的住宿标准表，北京两档分别为每晚 400 元和 550 元](docs/images/source.png)

</details>

## 核心能力

- **Agentic RAG：** 覆盖查询理解、检索、工具调用、证据整合与答案生成的完整流程。
- **智能任务编排：** 基于 LangGraph 实现任务路由、多步规划、执行与动态上下文管理。
- **混合检索：** Qdrant 向量检索 + BM25，通过 RRF 融合结果，支持 Reranker 重排。
- **多格式文档处理：** 支持 PDF、Word、Excel、Markdown 解析，保留文档结构与原始证据位置。
- **业务工具与权限控制：** 集成 MySQL 只读工具，实现员工身份校验、部门权限控制与业务数据查询。
- **证据核验与执行追踪：** 支持回答验证与修正，通过 FastAPI SSE 实时展示 Agent 执行过程。


## 快速开始

安装 Python 3.11 和 uv，在仓库根目录执行以下命令生成并检查模拟业务数据。此步骤无需调用在线模型。

```bash
uv sync --locked
uv run --locked python scripts/generate_structured_data.py
uv run --locked python scripts/validate_structured_data.py
```

完整对话需要 Docker Compose、聊天模型与 DashScope 凭据。按[部署指南](docs/deployment.md)初始化 MySQL 和 Qdrant 并构建索引后，启动应用。

```bash
./scripts/start_demo.sh
./scripts/status_demo.sh
```

打开 [Streamlit](http://127.0.0.1:18501) 或 [FastAPI 文档](http://127.0.0.1:18010/docs)。默认采用单 Worker 和演示令牌认证。业务工具只读，不能提交审批或付款。
