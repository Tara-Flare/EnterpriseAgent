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

## 核心实现

| 能力 | 实现与源码 |
| --- | --- |
| 任务路由 | [路由器](src/enterpriseagent/agent/router.py)区分制度问答、单项查询和[多步决策](src/enterpriseagent/agent/agentic.py)。查年假余额时可以直接调用业务工具。 |
| 多轮上下文 | [上下文处理](src/enterpriseagent/agent/context.py)根据追问更新城市、晚数和职级，区分假设条件与本人档案。 |
| 混合检索 | [文档处理](src/enterpriseagent/rag/ingestion/)保留来源位置。[混合检索](src/enterpriseagent/rag/retrieval/hybrid.py)用 RRF 融合 Qdrant 向量检索和 BM25 结果，可启用重排。 |
| 权限与溯源 | [业务工具](src/enterpriseagent/tools/business.py)校验员工访问范围。[原文预览](src/enterpriseagent/api/citation_preview.py)重新检查引用归属、文档权限和版本，支持 PDF、Excel、Word 和 Markdown。 |
| 核验与执行轨迹 | 增强验证模式可调用[证据核验器](src/enterpriseagent/agent/verifier.py)检查回答并尝试修正。FastAPI 通过 [SSE](src/enterpriseagent/api/sse.py) 向 Streamlit 发送进度与结果。 |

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
