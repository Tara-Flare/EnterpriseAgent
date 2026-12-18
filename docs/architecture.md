# EnterpriseAgent 系统架构

## 1. 设计目标

EnterpriseAgent 是一个面向企业制度问答与受控业务查询的 Agentic RAG 参考实现，重点解决四类问题：

1. **知识问题**：从经过审核的制度文档中检索、引用并生成可追溯答案。
2. **业务问题**：通过受控只读工具查询本人/授权范围内的结构化业务数据，而不是让模型猜测数值。
3. **复杂问题**：将制度规则、业务记录、确定性计算与多步工具调用组合为一个可审计回答。
4. **回答质量**：在输出前进行确定性检查与语义证据验证，并记录完整 Token/延迟/工具轨迹。

系统数据为虚拟企业「星辰科技」的虚拟制度与业务记录，不包含真实个人或公司数据。

## 2. 总体架构

```text
Browser / Streamlit UI (127.0.0.1:8501)
   │ 仅 HTTPX：/api/v1/me, /modes, /chat, /sessions*
   ▼
FastAPI 后端 (127.0.0.1:8010)
   ├─ Bearer API_TOKENS -> 员工编号 -> load_user_context（MySQL 可信身份）
   ├─ 固定产品模式：efficient(V1) / verified(V4 增强验证) / agentic(原始 Agentic)
   ├─ 进程内会话：随机 session_id、owner/mode 绑定、串行锁、容量上限与 TTL
   ├─ Adaptive Routing -> Naive/Advanced RAG / Single Agent / Agentic RAG
   ├─ Evidence Termination / Evidence Verifier v1.1 / Planning / Context Resolution
   ├─ 只读业务工具 + 文档 ACL（MySQL 连接按请求创建并关闭）
   └─ LazyRAG -> Qdrant(6333) + DashScope Embedding + qwen3-rerank + LLM API
```

![EnterpriseAgent 系统总体架构](../assets/architecture.svg)

![Agentic RAG 工作流](../assets/agent_workflow.svg)

架构图文件：[`assets/architecture.svg`](../assets/architecture.svg) · [`assets/agent_workflow.svg`](../assets/agent_workflow.svg)。

图示与实际实现保持一致：`efficient` / `verified` 经 Adaptive entry 执行，`verified` 在 Router 前运行 Context Resolution（有歧义时直接澄清），执行后进入 Evidence Verifier；原始 `agentic` 模式直接 `run_agentic`，跳过 Adaptive Router、Context Resolution 与 Evidence Verifier。Agentic 图只包含 `decide`、`execute_tools`、`respond` 三个 LangGraph 节点，`Observe` 在 `execute_tools` 内更新并作为 tool messages 返回下一次决策。Naive Dense 是 Adaptive 知识路径默认检索；Advanced Hybrid（Dense + BM25 → RRF → Rerank）用于 Single/Agentic 的 `search_knowledge` 或 `ADAPTIVE_RAG_MODE=advanced`。

## 3. 分层与组件

### 3.1 数据与知识层

- `configs/company.yaml`：虚拟企业规则配置（组织、职级、住宿标准、审批流程、假期等）。
- `configs/document_catalog.yaml`：25 份文档目录、角色访问范围、来源与版本。
- `data/documents/`：25 份已审核虚拟制度文档。
- `data/structured/`：100 名员工、100 条年假余额、300 条请假记录、500 条报销记录、500 条审批记录。
- `data/processed/`：Fixed-size / Markdown 结构感知 Chunk（JSONL）与统计 manifest。
- `data/evaluation/`：Gold Dataset（100 题，Dev 30 / Test 70）、Gold manifest、冻结评分依赖的候选/审计元数据。
- `sql/schema.sql`：MySQL 业务表结构与约束。

### 3.2 检索与 RAG 层

- `rag/ingestion/`：文档加载、Pydantic Schema 校验、Fixed-size 与 Markdown 结构感知切分。
- `rag/retrieval/`：
  - `DashScopeEmbedder`：`text-embedding-v4`、1024 维。
  - `QdrantVectorStore`：固定/结构感知双 Collection，过滤条件为 `status=active` 与 `allowed_roles`。
  - `BM25Retriever`：中文分词后的 BM25 与 RRF 融合。
  - `DashScopeReranker`：`qwen3-rerank`。
- `rag/pipeline.py`：Naive / Advanced RAG 问答闭环、结构化输出与 Chunk 级引用校验。
- `rag/lazy.py`：首次知识检索时才初始化 Qdrant/jieba/Embedding/Reranker，避免纯业务请求加载知识组件。

### 3.3 业务工具与权限层

- `tools/business.py`：只读工具 `get_employee_profile`、`get_leave_balance`、`get_leave_records`、`get_expense_claims`、`get_approval_status`。
- 权限由后端强制校验：
  - 普通员工只能查询本人数据；
  - 管理者仅能访问同部门员工；
  - 管理员权限不等于自动跨部门访问；
  - 所有工具只执行参数化 `SELECT`；应用 MySQL 用户只读。
- `summarize_expense_claims` 使用 `Decimal` 做金额汇总、晚数与上限约束校验，不依赖模型计算金额。

### 3.4 Agent 执行层

- `agent/graph.py`：单轮 LangGraph Agent（route → knowledge/business → respond）。
- `agent/nodes.py`：单轮工具路由、业务工具执行、参数 Schema、异常到业务状态映射。
- `agent/agentic.py`：有界多步循环，硬上限 `MAX_DECISIONS=5`、`MAX_TOOL_CALLS=8`、`MAX_RETRIEVALS=3`；原生 Function Calling、动态检索、证据上下文与统一引用；支持 Evidence Termination 的证据增益与无进展终止。
- `agent/router.py`：Adaptive Router，temperature=0.0 严格结构化分类 `knowledge / single / agentic`；不确定或异常保守降级 Agentic。
- `agent/adaptive.py`：模式配置、Router 执行、Single `unsupported` 最多一次升级、结果装饰与统计。
- `agent/session.py`：进程内多轮会话，历史最多 8 条、业务事实最多 4 条、事实 TTL 300 秒；每轮刷新可信身份与权限；身份/ACL/TTL 变化清理上下文。
- `agent/context.py`：有限结构化上下文继承（目标、年份、城市、职级、住宿晚数、记录编号、任务意图）；区分每晚标准与总上限任务；重写自包含问题；指代不明时请求澄清。
- `agent/planning.py`：工具规划状态与确定性守卫，区分用户要求/已获得/缺失事实，抑制审批记录后的无关档案查询，不新增独立 Planner 模型调用。
- `agent/verifier.py`：Evidence Verifier v1.1，详见下节。

### 3.5 在线证据验证（Evidence Verifier v1.1）

- **确定性检查**：引用标签有效性、结构化业务记录矛盾（金额/状态/费用类别/职级/部门/角色/日期）、审批通过≠已付款、记录缺失≠零、住宿总上限问题缺失计算结果等。
- **语义验证**：仅依据问题、可信身份、候选答案与实际授权证据，输出严格结构 `verdict / issues / requires_repair`；证据作为不可信数据处理。
- **一次修正**：发现矛盾或无依据结论时，最多一次仅基于现有证据修正并重新验证；不重新检索或调用业务工具；修复后仍失败则阻断并安全拒答。
- **非 success 状态**：直接标记 `skipped` 并保持原状态，不把跳过当成验证通过。
- **观测**：`verification_status`、`verifier_calls`、`verifier_latency_ms`、`verifier_token_usage`/可用性、矛盾/无依据计数、修复标记与错误信息；在线验证结果不等于离线正确性标签。

### 3.6 模式与 API 层

`FastAPI` 服务由服务端固定映射三种模式，客户端只能选择模式名称：

| 模式 | 配置 | 对应消融 |
| --- | --- | --- |
| `efficient`（默认） | Adaptive Routing + naive，其他优化关闭 | V1 |
| `verified` | Adaptive Routing + Termination + Verifier + Planning + Context | V4 增强验证模式（后续产品修复见限制说明） |
| `agentic` | 原始 `run_agentic`，所有新增优化关闭 | 原始 Agentic |

- `api/app.py`：lifespan 管理共享 HTTPX/LLM/LazyRAG；请求 ID；安全错误处理；日志不含问题正文/凭证/原始工具结果。
- `api/service.py`：模式映射、每请求 MySQLClient、线程池执行同步 Agent、AgentResult 到客户端脱敏响应转换。
- `api/sessions.py`：随机 `session_id`、owner/mode 绑定、单会话串行锁、容量上限与空闲 TTL、执行中 busy 保护。
- `api/schemas.py`：严格请求 Schema 与独立响应 Schema；只返回安全引用、工具名/状态/目的、路由/验证状态、Token/延迟/计数。

### 3.7 前端层

- `ui/api_client.py`：统一 HTTPX 客户端、超时与错误映射，消息 POST 不自动重试。
- `ui/app.py`：Streamlit 页面、`st.session_state` 凭证/用户/会话/模式/展示记录；切换用户/模式/新建对话清理后端会话与本地数据。
- `ui/components.py`：安全 Markdown（默认不执行不受信任 HTML）、可折叠引用与 Agent 轨迹、分阶段 Token/延迟展示、冻结实验摘要与 SVG 图表。

### 3.8 评估与评分层

- `evaluation/runner.py`：只读取问题、可信员工编号与多轮 user 消息；运行四系统 + Adaptive 适配器；逐任务持久化。
- `evaluation/scoring.py`：冻结评分规则 `phase4.2.3-scoring-v3`；状态/答案/证据/工具/权限/多轮评分；可选 Judge v3 解析不确定关键点，并检查额外事实陈述是否得到证据支持（包括必要关键点已确定的回答）。
- `evaluation/metrics.py`：严格分母、未解析/不可用显式记录、Token/延迟/工具/权限/多轮指标。
- `evaluation/storage.py`：运行 manifest / resume config 指纹 / 结果持久化。
- 冻结实验报告与图表位于 `docs/evaluation_report.md`、`docs/ablation_report.md`、`docs/scoring_protocol.md`、`docs/test_baseline_v1_summary.md` 与 `docs/figures/`。

## 4. 请求数据流（verified 模式多轮示例）

```text
用户：根据我的实际职级，计算我去上海出差3晚的住宿报销上限。
  -> FastAPI 认证并加载 E0002 可信身份
  -> Adaptive Router -> Agentic RAG
  -> get_employee_profile 获取实际职级 P1（授权工具）
  -> search_knowledge 检索住宿标准/金额计算规则
  -> 回答 400 元/晚 × 3 晚 = 1200 元
  -> Evidence Verifier v1.1 校验 -> passed
  -> 返回脱敏响应并保存会话历史

用户：如果换成杭州呢？
  -> 同一会话校验 owner/mode；Context Resolution 继承晚数 3、实际职级引用、总上限任务意图并更新城市杭州
  -> Agentic 检索杭州住宿标准，回答 300 元/晚 × 3 晚 = 900 元
  -> Evidence Verifier v1.1 校验 -> passed
```

若身份或权限发生变化，清理相关会话上下文；业务事实超过 TTL 时不再复用过期事实；服务重启后旧 `session_id` 返回 404，不伪造历史上下文。

## 5. 安全与边界

- 演示级 Bearer `API_TOKENS` 认证；不信任请求体中的 role/department/user_id。
- 默认服务仅绑定 `127.0.0.1`，通过 Remote SSH 端口转发访问。
- 文档 ACL 与业务工具权限由后端强制校验；不因模型输出绕过。
- 日志与错误响应不包含 Bearer 凭证、完整问题正文、原始业务工具结果、数据库凭证或异常堆栈。
- 禁止把 `.env`、凭证、日志、PID、缓存、虚拟环境或大型运行产物提交到公开仓库。

> 当前 verified 模式包含消融实验之后的上下文与 Verifier v1.1 缺陷修复；历史 V4 指标来自冻结实验版本，不代表修复后独立评估结果。
