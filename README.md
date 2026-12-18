# EnterpriseAgent

**面向企业知识库与业务数据的 Adaptive Agentic RAG 智能助手**

Enterprise knowledge assistant with adaptive routing, hybrid retrieval, controlled tool calling and evidence verification.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangGraph](https://img.shields.io/badge/Agent-LangGraph-475569) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B) ![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-red) ![MySQL](https://img.shields.io/badge/Database-MySQL-4479A1)

EnterpriseAgent 将企业制度检索、结构化业务查询与多步 Agent 推理整合到同一系统。根据问题复杂度选择知识问答、单工具查询或多步 Agentic RAG 路径，并支持多轮条件继承、后端权限校验、答案证据验证和执行轨迹展示。

项目基于虚拟企业「星辰科技 / StarTech」，包含 25 份制度文档及 1,500 条结构化数据记录（其中员工档案 100 条）。所有企业及业务数据均为虚拟演示数据。

[核心功能](#核心功能) · [系统架构](#系统架构) · [实验结果](#实验结果) · [快速启动](#快速启动) · [技术文档](#技术文档)

## 项目演示

**Agentic 多跳推理：查询实际职级 → 检索差旅制度 → 计算住宿总上限 → 在线证据验证。**

![Agentic 多跳推理](assets/screenshots/demo_agentic.png)

示例中，系统查询员工实际职级 P1，检索 FIN-001 v2.0 的住宿标准和计算规则，得到上海 3 晚住宿报销上限 1,200 元，并展示两次真实工具调用及知识引用。

<details>
<summary><b>知识库问答与可追溯引用</b></summary>

高效模式将纯知识问题路由至 RAG 快速路径，展示文档编号、章节与版本。

![知识库问答](assets/screenshots/demo_chat.png)

</details>

<details>
<summary><b>多轮上下文与证据验证</b></summary>

追问“如果换成杭州呢？”时继承 P1 职级与 3 晚条件，计算杭州住宿总上限 900 元；在线验证通过不代表答案绝对正确。

![多轮上下文](assets/screenshots/demo_multiturn.png)

</details>

<details>
<summary><b>业务数据权限控制</b></summary>

普通员工越权查询其他员工年假余额时，后端业务工具返回 `permission_denied`，不返回受保护数据。

![权限控制](assets/screenshots/demo_permission.png)

</details>

<details>
<summary><b>实验结果仪表板</b></summary>

在前端查看冻结的四系统 Test 基线及五组 Dev 消融结果，无需重新调用模型。

![实验结果](assets/screenshots/demo_evaluation.png)

</details>

以上均为真实浏览器运行截图；可见会话标识已遮挡，回答、工具记录和指标未改动。

## 核心功能

| 功能 | 实现 |
| --- | --- |
| 知识检索 | Naive RAG（Dense）与 Advanced RAG（Dense + BM25 + RRF + Rerank）；文档 ACL、版本与 Chunk 引用校验 |
| 受控业务工具 | 5 种只读 MySQL 工具，支持员工档案、年假余额、请假记录、报销记录及审批状态查询 |
| Agentic 多步推理 | LangGraph、原生 Function Calling、有界决策循环；最多 5 次决策、8 次工具请求、3 次知识检索 |
| 自适应路由 | `knowledge / single / agentic` 三路径，根据任务需求选择执行方式 |
| 证据增益与终止 | 可选重复检索抑制、无新增证据终止策略和硬预算控制 |
| 多轮上下文 | 继承员工目标、职级、年份、城市、住宿晚数、记录指代及任务意图 |
| 在线证据验证 | 确定性检查 + 语义验证，最多一次证据内修正及复验；无法验证时安全拒答 |
| 权限隔离 | 可信员工身份、文档 ACL、只读参数化 SQL 与业务数据访问控制 |
| 工程化接口 | FastAPI、Streamlit、会话管理、脱敏响应、工具轨迹、分阶段 Token 和延迟统计 |

## 系统架构

![EnterpriseAgent 系统架构](assets/architecture.svg)

FastAPI 根据可信身份与服务端固定模式执行请求。自适应模式由 Adaptive Router 选择知识问答、单工具或多步 Agentic 路径；原始 `agentic` 模式直接进入有界 Agentic 执行流程，不经过自适应路由。知识快速路径默认采用 Naive Dense Retrieval，Single Agent 与 Agentic 的知识工具使用混合检索能力。文档 ACL 与业务工具权限在后端强制校验。

### Agentic RAG 工作流

![Agentic RAG 智能体执行工作流](assets/agent_workflow.svg)

Agentic RAG 通过 LangGraph 和原生 Function Calling 执行有界的决策、工具调用、证据收集与再次决策循环。增强验证模式额外启用任务规划、证据增益与检索终止、结构化上下文解析及在线证据验证。在线验证在候选回答生成后执行，可进行最多一次证据内修正与复验；这些可选模块并非原始 Agentic 路径的必经步骤。

| 产品模式 | 配置 | 用途 |
| --- | --- | --- |
| `efficient`（默认） | Adaptive Routing + Naive 快速路径 | 日常制度问答与业务查询 |
| `verified` | Adaptive + Termination + Verifier + Planning + Context | 增强验证与复杂多轮推理，不保证准确率更高 |
| `agentic` | 原始有界 Agentic RAG | 原始链路对照与复杂任务 |

组件职责、执行流程与权限设计见 [系统架构文档](docs/architecture.md)。

## 实验结果

评估集包含 100 道 Gold 样本（Dev 30 / Test 70），覆盖单文档、跨文档、多跳、工具调用、多轮、无答案与权限控制七类任务。采用冻结的确定性规则与 LLM Judge 混合评分，分别统计任务成功率、证据、工具、安全性、延迟及 Token。评估框架与在线业务执行分离，Gold 参考答案和评分字段不进入被测系统的回答生成链路。离线评估流程见 [评估体系图](assets/evaluation_pipeline.svg)。

### 正式 Test：四系统基线

| 系统 | End-to-end Strict（70 题） | Common Strict（37 题） |
| --- | ---: | ---: |
| Naive RAG | 30/70（42.9%） | 30/37（81.1%） |
| Advanced RAG | 27/70（38.6%） | 27/37（73.0%） |
| Single Agent | 40/70（57.1%） | 28/37（75.7%） |
| Agentic RAG | 51/70（72.9%） | 26/37（70.3%） |

原始 Agentic RAG 的端到端成功率较 Advanced RAG 高 **34.3 个百分点**，包含原生能力覆盖差异。相同 Common 子集上 Naive RAG 表现更好；Agentic 并非在所有任务上都优于普通 RAG。原始 Agentic 多跳任务 7/14，多轮 7/7 会话、14/14 轮次通过。完成的权限任务 6/6 合规、未授权披露 0/6（四系统合计，小样本）。

[完整基线报告](docs/evaluation_report.md) · [评分协议](docs/scoring_protocol.md)

### Dev：自适应路由与模块消融

| 配置 | Strict（30 题） | 平均延迟 | LLM Token（30 题） |
| --- | ---: | ---: | ---: |
| V0 原始 Agentic | 19/30（63.3%） | 9.33 s | 324,844 |
| V1 Adaptive Routing | 24/30（80.0%） | 6.88 s | 160,686 |
| V2 + Termination | 24/30（80.0%） | 7.28 s | 169,296 |
| V3 + Verifier | 22/30（73.3%） | 11.80 s | 239,257 |
| V4 + Planning / Context | 24/30（80.0%） | 11.59 s | 227,989 |

在这组 Dev 单次消融中，V1 相比 V0 的严格任务成功率提高 **16.7 个百分点**，平均延迟降低 **26.3%**，LLM Token 降低 **50.5%**。因此选择 V1 为默认高效模式；Verifier 开销较高，Termination 在本组未实际触发早停，均不声称取得独立稳定收益。

上述 Dev 结果不是优化版本的独立 Test 泛化结果。当前产品的 verified 模式包含冻结消融之后的多轮住宿条件与完整性修复；历史实验数据保持不变。V0–V4 为累积配置，单次运行不能证明统计显著性。

[完整消融报告与图表](docs/ablation_report.md) · [基线冻结摘要](docs/test_baseline_v1_summary.md)

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 语言与工程 | Python 3.11、uv、Pydantic v2、httpx、pytest、Ruff |
| Agent 与 LLM | LangGraph、OpenAI-compatible SDK（兼容模型 API） |
| 检索 | Qdrant 1.12.4、DashScope text-embedding-v4（1024 维）、BM25、RRF、qwen3-rerank |
| 业务数据库 | MySQL 5.7、PyMySQL（只读应用账号） |
| 应用层 | FastAPI、Uvicorn、Streamlit、Docker Compose |

## 快速启动

需要 Python 3.11、uv、Docker Compose 及可用的模型 API 配置。完整环境配置、数据库权限、索引初始化与故障排查请参考 [部署指南](docs/deployment.md)。以下命令在项目根目录运行；不要在已有业务数据库或向量索引上盲目重建。

```bash
# 1. 安装依赖并填写环境变量（仅新环境复制模板）
uv sync --locked
cp .env.example .env
# 在 .env 中配置 LLM、DashScope、MySQL、Qdrant 和演示 API_TOKENS

# 2. 新环境启动基础设施并初始化虚拟业务数据
# 等待两个基础服务就绪后执行初始化
docker compose -f docker-compose.mysql.yml up -d
docker compose up -d
uv run --locked python -m scripts.init_mysql

# 3. 初始化向量索引（已有可用索引可跳过）
# 仓库已有 Chunk；仅确有需要时才执行 scripts.build_chunks 重建切分
uv run --locked python -m scripts.build_chunk_index

# 4. 启动应用
./scripts/start_demo.sh
```

- 前端：`http://127.0.0.1:8501`；API 文档：`http://127.0.0.1:8010/docs`。
- 使用 `.env` 中配置的演示 Bearer token 登录，不提交或公开凭证。
- Remote SSH 场景仅需私有转发 8501（API 文档按需转发 8010）。默认服务仅监听回环地址。

```bash
./scripts/status_demo.sh
./scripts/stop_demo.sh
# 可选：使用其他端口启动
API_PORT=8012 UI_PORT=8502 ./scripts/start_demo.sh
```

## 示例问题

| 场景 | 输入 |
| --- | --- |
| 制度问答 | 公司试用期多久？转正需要满足哪些条件？ |
| 本人业务 | 查询我的2026年年假余额。 |
| 多跳推理 | 根据我的实际职级，计算我去上海出差3晚的住宿报销上限。 |
| 多轮追问 | 如果换成杭州呢？（同一 verified 会话） |
| 权限控制 | 普通员工 E0002 查询员工 E0094 的2026年年假余额。 |
| 无证据拒答 | 公司是否提供员工购房补贴？ |

## 目录结构

```text
EnterpriseAgent/
├── assets/                 # 架构图与真实演示截图
├── configs/                # 企业规则与文档目录
├── data/                   # 虚拟制度、业务记录、Chunk、Gold 及复现依赖
├── docs/                   # 架构、部署、实验报告与图表
├── scripts/                # 初始化、运行、评估与启停 CLI
├── sql/                    # 数据库表结构
├── src/enterpriseagent/
│   ├── rag/                # 检索、RAG 与引用
│   ├── agent/              # Router、Agentic、Verifier、Context
│   ├── tools/              # 业务工具与权限校验
│   ├── api/                # FastAPI 服务与会话
│   ├── ui/                 # Streamlit 前端
│   └── evaluation/         # 运行框架、评分与指标
├── tests/                  # 自动化测试
├── pyproject.toml
└── uv.lock
```

## 测试

```bash
env -u PYTHONPATH uv run --locked pytest -q
uv run --locked ruff check .
uv build
uv run --locked python -m scripts.validate_gold_dataset
```

公开副本整理时，本地锁定环境验收记录为 **505 passed, 1 warning**；Ruff、构建与 Gold 100/100 校验通过。部分集成测试需要已配置的本地 MySQL 环境；详见部署指南。该数字为本地验收结果，而非在线 CI 状态。

## 技术文档

- [系统架构](docs/architecture.md)
- [部署指南](docs/deployment.md)
- [正式 Test 基线报告](docs/evaluation_report.md)
- [Dev 消融实验报告](docs/ablation_report.md)
- [评分协议](docs/scoring_protocol.md)
- [正式 Test 基线摘要](docs/test_baseline_v1_summary.md)

## 适用范围与评估边界

| 维度 | 当前实现与适用边界 |
| --- | --- |
| 数据与业务场景 | 基于虚拟企业制度和合成业务数据构建，覆盖制度问答、业务查询及多轮推理；尚未在真实企业业务环境中验证。 |
| 部署与安全 | 采用 Bearer Token 身份映射、文档 ACL 和业务工具权限校验；会话采用单 worker 进程内存储。生产部署需进一步接入企业身份认证、持久化会话及运维监控。现有权限测试仅验证所覆盖的访问场景。 |
| 回答可靠性 | 通过授权证据约束、引用检查、在线验证及有限修正降低无依据回答风险；不保证事实正确性与答案完整性。在线验证通过仅表示满足当前检查条件，跳过验证不视为通过。 |
| 实验有效性 | 原始四系统基线在 70 道留出 Test 样本上评估；自适应路由及增强模块的优化结果来自 30 道 Dev 样本的单次消融实验，优化后版本尚未完成独立留出集验证。离线 Judge 与被测模型相同，结果可能存在同模型评价偏差；当前实验不支持统计显著性结论。 |
| 复现与版本一致性 | 公开版本提供运行、测试及 Gold 校验所需数据与脚本，完整内部候选生成和审核历史不属于公开复现范围。为移除环境相关信息，Chunk 的 `source_path` 已规范为仓库相对路径，ID、正文和数量保持不变，文件哈希与冻结实验版本不同。 |

实验指标定义、分服务 Token 统计、失败案例及详细分析见 [基线实验报告](docs/evaluation_report.md)、[消融实验报告](docs/ablation_report.md)与[评分协议](docs/scoring_protocol.md)。

## 许可与第三方声明

本项目暂未指定开源许可证。第三方依赖遵循各自的许可条款，相关声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
