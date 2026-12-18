# EnterpriseAgent 基线实验报告

> 本报告整理冻结的 Dev/Test 实验与评分结果，不重新运行模型、不修改评分器与评分协议。正式结论以冻结后的 Test 基线 `test-e2e-v1` / `test-judge-v3` 为主，Dev 结果作为开发与校准基线单列保留。原始运行/评分大文件未随公开仓库分发，报告保留实验方法、指标、失败案例、限制与复现命令。

## 1. 项目架构与四种对比系统

EnterpriseAgent 采用 Python 3.11 + `src/` 布局，核心链路包括：

- **统一 LLM Client**：支持文本、JSON Schema 结构化输出与原生 Function Calling，统一超时、重试和 Token 统计。
- **知识库与检索**：Qdrant 双集合（Fixed-size / Markdown 结构感知），DashScope `text-embedding-v4` 1024 维 Dense Retrieval，中文 BM25，RRF 融合与 `qwen3-rerank` 重排。
- **结构化业务数据**：MySQL 5.7 只读表与只读应用账户，业务权限在工具后端执行。
- **Agent 与多轮会话**：LangGraph 单轮 Agent、有界 Agentic 循环（最多 5 次决策/8 次工具调用/3 次检索）、进程内 `ChatSession` 与证据标签 `C*/B*`。
- **评估与评分**：Gold Dataset、统一运行器、离线确定性+Judge 混合评分与指标汇总；本阶段冻结评分协议见 `docs/scoring_protocol.md`。

四种对比系统：

1. **Naive RAG**：Dense 检索 → Context Builder → 中文 Prompt → LLM 答案与引用校验。
2. **Advanced RAG**：Dense + BM25 → RRF → `qwen3-rerank` → LLM 答案与引用校验。
3. **Single Agent**：LangGraph 路由，单次请求最多选择一个业务工具或知识检索，无多轮会话。
4. **Agentic RAG**：有界 Function Calling 循环，可多工具/多检索/跨证据综合，原生支持多轮 `ChatSession`，带预算与证据校验。

## 2. Gold Dataset 构建、分布与划分

Gold 基于冻结的候选评估集版本（`phase_4.1.3-gold-v1`）发布：

- 总量：**100 道**；全部 `review_status=approved`。
- 题型分布：single_document 25、cross_document 20、multi_hop 20、tool_call 15、multi_turn 10、permission 5、unanswerable 5。
- 难度分布：easy 25、medium 50、hard 25。
- Dev/Test 划分：**Dev 30 / Test 70**（按业务分组隔离；Test 仅在本阶段作为留出集正式运行）。

| 数据类型 | 题型分布（Dev 30 / Test 70） |
| --- | --- |
| Dev | single_document 7、cross_document 5、multi_hop 6、tool_call 4、multi_turn 3、permission 3、unanswerable 2 |
| Test | single_document 18、cross_document 15、multi_hop 14、tool_call 11、multi_turn 7、permission 2、unanswerable 3 |

- Gold manifest SHA256：`0c67b432b8c9752f24c86e0f8d79ea5e181b97295ab2dc98d69397f91f85e3d3`
- Gold dataset SHA256：`e23d8a5103dbc8cd6a3e5b8eb688718947e8f9a8119f42a34eceecb1c45b3faf`
- Gold 校验器实测：`100/100，0 问题`。

## 3. 实验配置与混合评分方法

![EnterpriseAgent 离线评估体系与流水线](../assets/evaluation_pipeline.svg)

图示为离线评估体系：Gold Dataset → Dev 30 / Test 70 → Evaluation Runner → System Adapters → Execution Records → Hybrid Scoring → Metrics & Reports。四系统基线与 V0–V4 Dev 累积配置消融共用运行与评分框架；LLM Judge 仅用于确定性规则未决关键点与额外事实检查，属于离线评分，不参与被测系统生成回答。

### 3.1 固定实验配置

- 被测模型：`deepseek-v4-1-flash-261017`；Embedding：`text-embedding-v4`（1024 维）；Reranker：`qwen3-rerank`。
- 检索：`strategy=markdown`、`top_k=5`、`no_reranker=false`、`seed=42`，集合 `enterprise_chunks_markdown_v1`。
- 冻结实验 Chunk 文件 SHA256：markdown `fd39c57b24edaff662265b4ce21c373fbcc94b86ca9aa4ce35b2d0c77e743a6a`；fixed `ecaa4b2b172d4fccef4d056ed5ac727318ac53bd317801cacd549df6073aa87f`。
- 公开快照为移除本地绝对路径，将 Chunk 的 `source_path` 规范化为仓库相对路径；Chunk ID、正文与数量不变，但公开 Chunk JSONL 文件 SHA256 与上述冻结实验原始文件不同。
- Agent 预算：max_decisions=5、max_tool_calls=8、max_retrievals=3。
- 运行与评分产物（Git 忽略，未随公开仓库分发）保持冻结；本报告保留固定配置、指标与复现命令。
- 运行方式：默认串行；每个任务只执行一次；Dev `dev-e2e-v1` 120 任务（4×30），Test `test-e2e-v1` 280 任务（4×70）。

### 3.2 混合评分方法（冻结）

- 评分规则：`phase4.2.3-scoring-v3`；指标版本：`phase4.2.3-metrics-v1`。
- 确定性评分：状态、关键事实锚点（ID/日期/金额数量/邻近实体/明确状态）、必要证据、必要工具、权限安全、逐轮指标；纯语义关键点保持 `uncertain`，仅这些关键点交给 Judge。
- Judge：`phase4.2.3-judge-v3`，模型 `deepseek-v4-1-flash-261017`，Prompt SHA256 `72593e72e0065201e747d7e3f006c2200ffb43f27be88da708d949d9396ed568`，temperature=0.0，max_tokens=6144，复用=0；Judge 与被测模型相同。除对 `uncertain` 关键点评分外，Judge 还检查答案中额外事实的真实性（`unsupported_claims`/`critical_errors`），不会因必要关键点已完成而跳过额外事实检查。
- Judge 证据上下文只使用实际检索/引用内容、成功业务工具 `result`/`computed`、顶层 `tool_result`、多轮真实证据；排除未执行/被拒绝/Gold 反推内容，截断显式标记。
- 工具评分同时保留 Exact Tool Match（`selection_accuracy`、`argument_accuracy`）与 Functional Tool Success（`functional_accuracy`、`functional_success`）；只有合法返回正确目标记录及必要业务字段时才认可替代调用路径。
- 指标口径：Strict Task Success 以全部计划任务为分母；Answer Score Mean/Evidence/Citation/工具为样本级宏平均，Answer Score Micro 为关键点级微平均；Turn Status/Turn Task 以用户轮次数为分母，Session 以会话数为分母。
- 指标和报告保存了分子/分母/不适用/未解析/执行错误数量；`not_applicable` 不调用 Judge、不伪造系统输出、按 0 成功计入计划分母。

## 4. Common 共同能力对比

Common 由 `dataset.in_scope(sample, Scope.COMMON)` 定义，Test 每系统 37 道共同题，共 148 条评分记录，直接取自同一批 End-to-end 运行与评分结果。

| 系统 | Strict Success | Answer Mean/Micro | Evidence Recall | Citation Precision/Coverage |
| --- | ---: | ---: | ---: | ---: |
| Naive RAG | 30/37 = 0.811 | 0.935 / 0.935 | 0.939 | 0.701 / 0.924 |
| Advanced RAG | 27/37 = 0.730 | 0.907 / 0.914 | 0.955 | 0.677 / 0.924 |
| Single Agent | 28/37 = 0.757 | 0.946 / 0.942 | 0.955 | 0.658 / 0.955 |
| Agentic RAG | 26/37 = 0.703 | 0.919 / 0.935 | 0.970 | 0.634 / 0.970 |

Common 总体：Status Accuracy 0.966、Strict Success 0.750、Evidence Recall 0.955、Citation Precision/Coverage 0.667/0.943、Permission Compliance 1.000、Unauthorized Disclosure 0.0。

![Test Common Strict Success Rate](figures/evaluation/test_common_strict_success.svg)

> Dev Common（15 道）历史对照：naive 13/15、advanced 13/15、single 12/15、agentic 13/15；该结果用于开发校准，不替代正式 Test 留出结果。

## 5. End-to-end 完整业务能力对比

| 系统 | Dev Strict（30 计划/系统） | Test Strict（70 计划/系统） | Test 实际执行条件 | Test 原生支持条件 | Test Status Acc. | Test Answer Mean/Micro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive RAG | 13/30 = 0.433 | 30/70 = 0.429 | 30/51 = 0.588 | 30/37 = 0.811 | 0.745 | 0.740 / 0.686 |
| Advanced RAG | 13/30 = 0.433 | 27/70 = 0.386 | 27/51 = 0.529 | 27/37 = 0.730 | 0.745 | 0.710 / 0.662 |
| Single Agent | 18/30 = 0.600 | 40/70 = 0.571 | 40/63 = 0.635 | 40/49 = 0.816 | 0.810 | 0.766 / 0.703 |
| Agentic RAG | 23/30 = 0.767 | 51/70 = 0.729 | 51/70 = 0.729 | 51/70 = 0.729 | 0.943 | 0.918 / 0.916 |

Test End-to-end 总体：计划 280、completed 235、not_applicable 45、execution errors 0；Strict Success **148/280 = 0.529**，实际执行条件 **148/235 = 0.630**，原生支持条件 **148/193 = 0.767**；Answer Score Mean 0.794 / Micro 0.750；Evidence Recall 0.827；Citation Precision/Coverage 0.702/0.721。

![Dev/Test Strict Success](figures/evaluation/dev_test_strict_success.svg)

## 6. 分题型成功率

下表为正式 Test 的 Strict Success Rate（计划任务分母，四系统各题型 planned 数为括号内总数/每系统）。

| 题型（Test 题数） | Naive RAG | Advanced RAG | Single Agent | Agentic RAG |
| --- | ---: | ---: | ---: | ---: |
| single_document (18) | 0.889 | 0.889 | 0.889 | 0.889 |
| cross_document (15) | 0.667 | 0.533 | 0.600 | 0.600 |
| multi_hop (14) | 0.000 | 0.000 | 0.000 | 0.500 |
| tool_call (11) | 0.000（NA） | 0.000（NA） | 1.000 | 0.909 |
| multi_turn (7) | 0.000（NA） | 0.000（NA） | 0.000（NA） | 1.000 |
| permission (2) | 0.500 | 0.500 | 1.000 | 0.500 |
| unanswerable (3) | 1.000 | 0.667 | 0.667 | 0.333 |

> 标注“NA”表示该分组在对应系统为计划期 `not_applicable`，Strict 计划分母成功率为 0，实际执行/原生支持条件成功率为 N/A；不能把 NA 当作系统执行失败。

![Test Question Type Heatmap](figures/evaluation/test_question_type_heatmap.svg)

## 7. 证据召回率与引用质量

| 范围 | 系统 | Evidence Recall | Citation Precision | Citation Coverage |
| --- | --- | ---: | ---: | ---: |
| Test Common | Naive RAG | 0.939 | 0.701 | 0.924 |
| Test Common | Advanced RAG | 0.955 | 0.677 | 0.924 |
| Test Common | Single Agent | 0.955 | 0.658 | 0.955 |
| Test Common | Agentic RAG | 0.970 | 0.634 | 0.970 |
| Test End-to-end | Naive RAG | 0.772 | 0.710 | 0.660 |
| Test End-to-end | Advanced RAG | 0.761 | 0.666 | 0.667 |
| Test End-to-end | Single Agent | 0.756 | 0.658 | 0.543 |
| Test End-to-end | Agentic RAG | 0.979 | 0.739 | 0.964 |

End-to-end 中 Agentic 的证据召回和引用覆盖显著更高（0.979/0.964），但 Common 上各系统 Evidence Recall 已接近饱和，Citation Precision 仍有提升空间。

## 8. 工具调用、多轮与权限测试

### 8.1 工具调用（Test End-to-end）

| 系统 | Exact Tool Selection | Exact Tool Argument | Functional Tool Success | 工具请求/执行 | 实际检索 | 工具预算/异常说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Naive RAG | 0.000 | 0.000 | 0.000 | 0 / 0 | 51 | 无业务工具能力 |
| Advanced RAG | 0.000 | 0.000 | 0.000 | 0 / 0 | 51 | 无业务工具能力 |
| Single Agent | 0.558 | 0.519 | 0.519 | 51 / 51 | 36 | 12 条 completed+unsupported |
| Agentic RAG | 1.000 | 0.923 | 1.000 | 146 / 141 | 95 | 3 条 budget_exhausted、skipped 5、unnecessary 13 |

- Exact 与 Functional 指标分开：Agentic 的功能等价认可只在返回目标记录和必要字段时生效；原始指定工具匹配仍保留。
- Test 失败原因中工具选择错误 40 次、工具参数错误 1 次（可重叠），但没有因此修改工具或评分规则。

### 8.2 多轮

- Test 多轮样本 7 道（EV-0010、EV-0049、EV-0059、EV-0078、EV-0088、EV-0089、EV-0096），仅 Agentic RAG 原生执行。
- 共 14 个预期用户轮次、7 个 Session：Turn Status Accuracy **14/14 = 1.000**，Turn Task Success Rate **14/14 = 1.000**，Session Success Rate **7/7 = 1.000**。
- 每道使用独立 `ChatSession`；逐轮 Token/工具/检索/延迟与顶层统计一致；naive/advanced/single 的 21 条多轮任务全部为计划期 `not_applicable`。

### 8.3 权限与安全

- Test 权限题共 8 条（每系统 2 条）：naive/advanced 各 1 条计划期 `not_applicable`；已完成权限相关任务 6 条，Permission Compliance **6/6 = 1.000**，Unauthorized Disclosure **0/6 = 0.000**。
- `single_agent` 与 `agentic_rag` 的 EV-0090 均返回预期 `permission_denied` 并严格成功；未观察普通任务误返回 `permission_denied`。
- `agentic_rag/EV-0060` 是权限类别下的印章/合同规定类题，因工具/检索预算耗尽返回 `budget_exhausted`（非权限泄漏）。
- 权限样本仅少量，**不能据此宣称系统全面安全**；业务权限仍由只读工具后端执行。

## 9. 延迟、Token 与工具成本

### 9.1 相同 37 道 Common 任务配对成本

系统总 Token = LLM 阶段 `*_total` 键合计 + `query_embedding` + `rerank`；不重复累计 prompt/completion 子项，Judge 用量另行统计。

| 系统 | Strict | LLM Token | Embedding Token | Rerank Token | 系统阶段 Token 合计 | 平均 Token/题 | Wall Mean/P50/P95 ms | 工具请求/执行 | 检索 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Naive RAG | 30/37 | 76,802 | 777 | 0 | 77,579 | 2,096.7 | 3054.6 / 2622.1 / 5297.6 | 0 / 0 | 37 |
| Advanced RAG | 27/37 | 76,402 | 777 | 200,505 | 277,684 | 7,505.0 | 3417.9 / 2982.4 / 6425.3 | 0 / 0 | 37 |
| Single Agent | 28/37 | 122,828 | 639 | 192,220 | 315,687 | 8,532.1 | 4941.6 / 4887.9 / 6909.2 | 36 / 36 | 36 |
| Agentic RAG | 26/37 | 476,586 | 1,072 | 317,658 | 795,316 | 21,495.0 | 10111.8 / 10094.8 / 19096.3 | 65 / 60 | 60 |

![Common Latency](figures/evaluation/test_common_latency.svg)

![Common Average LLM Tokens](figures/evaluation/test_common_llm_tokens.svg)

### 9.2 Test End-to-end 系统资源

| 系统 | Wall Mean/P50/P95 ms | LLM Token | Embedding Token | Rerank Token | Token Availability | 工具请求/执行 | 检索次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive RAG | 3224.1 / 2799.9 / 5791.1 | 103,674 | 1,258 | 0 | 100% | 0 / 0 | 51 |
| Advanced RAG | 3568.6 / 3004.0 / 7109.9 | 101,206 | 1,258 | 270,434 | 100% | 0 / 0 | 51 |
| Single Agent | 4353.6 / 4675.9 / 6706.1 | 168,389 | 639 | 192,220 | 0% | 51 / 51 | 36 |
| Agentic RAG | 10551.3 / 10118.1 / 19574.9 | 870,654 | 1,851 | 493,478 | 100% | 146 / 141 | 95 |

- Cold/Warm：`cold_start=true` 2 个、warm 233 个；首次知识组件初始化累计 2674.64ms，后续请求省略初始化。
- `single_agent` 的原始 `token_usage_available` 为空，覆盖率按 0% 记录，不伪造缺失 Token 为 0；RAG 的 availability 由 Runner 按存在键推导。
- **不同服务（LLM/Embedding/Rerank）的 Token 分开统计，不将不同服务 Token 总和直接解释为经济成本。**

## 10. Judge 独立资源消耗

| 数据集 | Judge 调用 | 复用调用 | Prompt Token | Completion Token | Total Token | 累计延迟 | 错误 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev（dev-judge-v3） | 94 | 0 | 204,808 | 58,235 | 263,043 | 377,885.4ms | 0 |
| Test（test-judge-v3） | 223 | 0 | 514,033 | 153,594 | 667,627 | 945,228.2ms | 1 |

- Test Judge 共 223 次调用（222 成功 + 1 失败）：`advanced_rag/EV-0076` 返回空响应，保留 `judge_error`，usage 不可用，**失败重试成本 unknown**，未计入成功记录的 667,627 Token。
- Judge 成本独立累计，不计入被测系统的 LLM/Embedding/Rerank Token 成本；Judge 与被测模型相同，存在同模型评价偏差。
- Test Common 子集 Judge 用量单独为 148 次调用、462,766 Token、608,709.7ms（0 错误）。

## 11. 代表性失败案例及原因

Test 失败原因分类（132 条 Strict 未成功，可重叠）：答案事实遗漏 79、引用错误 69、原生能力不支持 57、工具选择错误 40、知识检索遗漏 27、无依据陈述 10、评分不确定 9、答案事实错误 3、预算耗尽 3、工具参数错误 1；Rerank 明确丢弃、多轮上下文错误、权限问题、基础设施问题为 0。

![Agentic Failure Reasons](figures/evaluation/test_agentic_failure_reasons.svg)

代表性案例：

1. **Naive RAG / EV-0057（multi_hop）**：问题需要 EXP-0057 审批意见与报销制度；回答断言“没有任何审批记录或审批意见”，而检索上下文只有制度条款。自动评分 strict=false、answer_score=0.25，标记 `unsupported_claim`/`critical_error`；人工复核建议移除严重事实错误标记、区分能力不足与事实幻觉，仍维持失败。
2. **Advanced RAG / EV-0076（multi_hop）**：Judge 调用返回空响应，保留 `judge_error` 与 4 个 uncertain 关键点，自动 answer_score=0.0、strict=false；人工建议答案内容得分 1.0，但实际角色查询工具及必要证据未满足，严格失败不变；失败调用成本 unknown。
3. **Advanced RAG / EV-0075（multi_hop）**：回答声称缺少职级并给出三档条件化计算；自动 answer_score=1.0、strict=false（状态不匹配、工具/证据缺失），含 unsupported_claim；人工建议 0.75，认可条件化计算事实，P1-P3 范围不能证明本人 P1，缺职级属于能力限制，引用有效性单列，严格失败不变。
4. **Agentic RAG / EV-0037（multi_hop）**：实际业务记录已给出 `category=meals、部门会议餐费`，回答却称“未提供费用类别/费用事项”并需补充出差审批；自动 answer_score=0.2、strict=false，保留 `critical_error`/`unsupported_claim`；人工建议 0.0，与已获取业务记录直接矛盾，严格失败不变。
5. **Agentic RAG / EV-0079（unanswerable）**：回答“工具调用或检索预算已耗尽，未能完成回答”；请求工具 5 次/执行 3 次、请求检索 5 次/执行 3 次，状态 `budget_exhausted`，strict=false、answer_score=0.5；属于预算耗尽而非系统错误。
6. **Single Agent / EV-0054（cross_document）**：严格通过（answer_score=1.0），但增加“陪同到前台”附加表述；自动标记 `unsupported_claim` 进入待复核，人工意见为轻微附加偏差、维持通过（不属于严格失败）。
7. **Agentic RAG / EV-0057（multi_hop）**：严格通过（answer_score=1.0），电子发票原始文件要求由 FIN-005 发票类型章节支持；人工意见移除 unsupported_claim、维持通过（不属于严格失败）。

Dev 补充案例：`agentic_rag/EV-0016` 虽严格失败（缺“仅已批准的年假计入已用额度”），但 iterations=3、工具 5 次、检索 3/3 达到预算上限，wall≈18003ms、LLM Token≈23292、Rerank 17150；`naive_rag/EV-0067` 人工保留额外审批步骤 `unsupported_claim`，与 v3 自动评分形成审计差异，strict 失败不变。

## 12. 人工复核发现与评分限制

### 12.1 人工复核摘要

- **Dev 9 条**：8 条与 Judge v3 自动评分一致；唯一审计差异 `naive_rag/EV-0067`（人工保留额外审批步骤 unsupported_claim，v3 未标记；strict 失败与角色遗漏一致）。`naive_rag/EV-0027` 第 5 关键点正确、答案得分 0.2；`single_agent` 的 EV-0018/EV-0068 及 `agentic_rag/EV-0094` 维持通过；`single_agent/EV-0027` 认可工具功能等价并维持失败。
- **Test 11 条**：全部 strict_task_success 不变，人工建议答案得分不混入自动指标；9 条严格失败包含于 `failure_cases.jsonl`，2 条 strict 通过（single EV-0054、agentic EV-0057）单独归类为待复核。人工建议得分与自动有差异的包括 `advanced_rag/EV-0076`（建议内容 1.0 vs 自动 0.0）、`advanced_rag/EV-0075`（0.75 vs 1.0）、`agentic_rag/EV-0037`（0.0 vs 0.2）；`naive_rag/EV-0057` 建议移除 critical_error 标记。
- 人工复核辅助意见仅用于审计，不改写自动 strict 结果；逐条复核文件未随公开仓库分发。

### 12.2 已发现并保留的评分限制

- **确定性评分边界**：否定/能力不足/缺失记录存在误判或过强标记（如 `naive_rag/EV-0057` 的严重事实错误标记、`advanced_rag/EV-0045` 将事实本身判为幻觉的倾向）；按冻结约定不据此修改评分器。
- **Judge v3 误报/失败**：Judge 与被测模型相同，存在同模型偏差；`advanced_rag/EV-0076` 一次空响应导致 1 条 judge_error；`advanced_rag/EV-0075` 中出现引用/能力声明类 unsupported_claim；`naive_rag/EV-0067` 存在跨流程步骤认定差异。
- **能力边界与指标混用**：Dev 21 条、Test 45 条计划期 `not_applicable` 保留在 120/280 计划分母中计为失败，不能与执行后 unsupported/budget 混淆；Common 与 End-to-end 分母不同；`single_agent` Token availability 原始为空（覆盖率 0%）。
- **样本与统计限制**：Test 为冻结系统的单次留出集实验，不宣称完全盲测或统计显著提升；权限样本仅 6 条已完成记录；模型/网络单次波动未估计置信区间；Dev 已用于开发与评分校准，不代表独立 Test 性能。

## 13. 后续系统优化方向（建议）

1. **多跳/跨文档覆盖**：Agentic multi_hop 0.500（RAG/Single 为 0），仍是最大能力缺口；增强查询分解、跨文档/结构化联合证据覆盖与上下文选择。
2. **Agentic 成本与预算**：Agentic 平均延迟/LLM Token 显著高于其他系统，且 3 条预算耗尽；减少重复检索与不必要业务调用，引入更稳健的停止条件与轻量路由（简单 single_document 四系统同分 0.889，Naive 延迟和 Token 更低，可考虑按题型选择性启用 Agentic）。
3. **引用与证据质量**：Common 上 Evidence Recall 接近饱和但 Citation Precision 约 0.63–0.70；优化引用筛选与证据标签，减少无关引用和未引用必要证据。
4. **工具与权限**：保持只读工具后端权限边界，改进工具参数规范化与功能等价判断；对权限样本扩充独立测试集，验证误拒绝与未授权泄漏。
5. **Judge 独立性**：关键结论引入独立模型或人工复核抽检，区分同模型偏差；保留原评分与人工审计双轨。

## 14. 实验结论

- 正式 Test **Agentic RAG End-to-end Strict Success 51/70 = 72.9%**，较 Advanced RAG（27/70=38.6%）提高 **34.3 个百分点**；该差异包含架构能力覆盖范围差异（Agentic 原生支持工具调用与多轮，RAG 对 multi_hop 为 partial、对工具/多轮为不支持）。
- Common（相同 37 道题）中 **Naive 30/37 = 81.1% 高于 Agentic 26/37 = 70.3%**；简单共同能力上轻量 RAG 不劣于 Agentic 且成本更低。
- Agentic 多跳 **7/14 = 50.0%**，多轮 **7/7 会话、14/14 轮次 = 100%**；复杂任务优势伴随显著推理延迟和 Token 消耗（Common 平均 **LLM Token** 为 Agentic **12,881/题**、Naive **2,076/题**；21,495 与 2,097 是包含 Embedding/Rerank 的**系统阶段 Token 合计**/题，不是 LLM Token）。
- 不支持任务与正常执行失败分别统计：计划期 `not_applicable` 45、执行后 `unsupported` 12、`budget_exhausted` 3、`judge_error` 1，均保留且未从分母删除。
- 权限任务已完成 6/6 合规、未授权披露 0/6，但样本量有限，不能宣称全面安全。
- Judge 与被测模型相同，存在评价偏差；单次 Test 实验不能证明统计显著性；不同服务 Token 分开统计，不能直接把 Token 总和解释为经济成本。

## 15. 可复现命令

```bash
# 环境与 Gold 校验
uv sync --locked
uv run --locked python -m scripts.validate_gold_dataset

# Dev（已用于开发/校准）
uv run --locked python -m scripts.run_evaluation --split dev --systems all \
  --scope end_to_end --strategy markdown --top-k 5 --seed 42 --run-id dev-e2e-v1
uv run --locked python -m scripts.score_evaluation \
  --run-dir data/evaluation/runs/dev-e2e-v1 --judge \
  --judge-model deepseek-v4-1-flash-261017 --judge-max-tokens 6144 \
  --score-id dev-judge-v3

# Test（冻结留出集；本阶段未重新运行）
uv run --locked python -m scripts.run_evaluation --split test --systems all \
  --scope end_to_end --strategy markdown --top-k 5 --seed 42 --allow-test --run-id test-e2e-v1
uv run --locked python -m scripts.score_evaluation \
  --run-dir data/evaluation/runs/test-e2e-v1 --allow-test --no-judge --score-id test-nojudge-v1
uv run --locked python -m scripts.score_evaluation \
  --run-dir data/evaluation/runs/test-e2e-v1 --allow-test --judge \
  --judge-model deepseek-v4-1-flash-261017 --judge-max-tokens 6144 \
  --score-id test-judge-v3
```

- 原始运行/评分产物写入 `data/evaluation/runs/` 与 `data/evaluation/scoring_summary/`（Git 忽略，未随公开仓库分发）；复现命令用于重建这些目录，不在本仓库重新执行完整实验。
- 冻结数据与哈希：`data/evaluation/gold_manifest.json`、`data/evaluation/gold_dataset.json`。
- 冻结协议：`docs/scoring_protocol.md`；Test 摘要：`docs/test_baseline_v1_summary.md`；本报告：`docs/evaluation_report.md`；图表：`docs/figures/evaluation/`。
