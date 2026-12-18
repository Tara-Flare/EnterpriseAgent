# 正式 Test 基线摘要（脱敏）

## 基线与哈希

- 实验：`test-e2e-v1`（split=test、scope=end_to_end、seed=42、markdown、top_k=5）
- 运行与评分产物（Git 忽略，未随公开仓库分发）保持冻结，指标与摘要随文档发布。
- Gold manifest SHA256：`0c67b432b8c9752f24c86e0f8d79ea5e181b97295ab2dc98d69397f91f85e3d3`
- Gold dataset SHA256：`e23d8a5103dbc8cd6a3e5b8eb688718947e8f9a8119f42a34eceecb1c45b3faf`
- 原始运行结果与评分记录的 SHA256 记录于运行 manifest（未随公开仓库分发）；本摘要保留冻结指标与结论，不重新生成或重跑结果。
- 评分规则 `phase4.2.3-scoring-v3`；指标版本 `phase4.2.3-metrics-v1`
- Judge：`deepseek-v4-1-flash-261017`，Prompt `phase4.2.3-judge-v3`，Prompt SHA256 `72593e72e0065201e747d7e3f006c2200ffb43f27be88da708d949d9396ed568`，temperature=0.0，max_tokens=6144，reused=0，input_hashes=214，模型与被测系统相同

## 任务与完整性

- 280 个计划任务（四系统各 70）：completed 235、not_applicable 45、system_error 0、infrastructure_error 0。
- capability：supported 193、partial 42、unsupported 45。
- 45 条计划期 `not_applicable`；12 条实际执行后返回 `unsupported`（single_agent）；3 条 `budget_exhausted`（agentic EV-0079/EV-0060/EV-0080）；1 条 `judge_error`（advanced EV-0076）。
- 多轮 7 道仅在 agentic 执行：14 用户轮次、7 Session；Turn Status/Task 14/14，Session 7/7。

## 自动评分基线（冻结规则，未混入人工建议得分）

| 范围 | naive_rag | advanced_rag | single_agent | agentic_rag | 总体 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common Strict（37 计划/系统） | 30/37 | 27/37 | 28/37 | 26/37 | 111/148 = 0.750 |
| End-to-end Strict（70 计划/系统） | 30/70 | 27/70 | 40/70 | 51/70 | 148/280 = 0.529 |
| 实际执行条件（completed 235） | 30/51 | 27/51 | 40/63 | 51/70 | 148/235 = 0.630 |
| 原生支持条件（supported 193） | 30/37 | 27/37 | 40/49 | 51/70 | 148/193 = 0.767 |

- End-to-end：Status Accuracy 0.821；Answer Mean/Micro 0.794/0.750；Evidence Recall 0.827；Citation Precision/Coverage 0.702/0.721；Exact Tool Match selection/argument 0.506/0.469；Functional Tool Success 0.494；Permission Compliance 1.000；Unauthorized Disclosure 0.0；Abstention Accuracy 0.750。
- 权限完成 6/6 合规、未授权披露 0/6；agentic multi_hop 7/14；needs_human_review 11；scoring_error 1。
- Judge 用量：223 次调用（222 成功 + 1 失败，复用 0），成功记录 Prompt 514033 / Completion 153594 / Total 667627 Token，延迟约 945228.2ms；失败调用 `advanced_rag/EV-0076` usage 不可用，重试成本 `unknown`。

## Common 子集配对成本（同 37 道题，阶段 Token 不重复累计）

| 系统 | Strict | LLM Token | Embedding | Rerank | 系统总 Token | 平均 Token/题 | Wall Mean/P50/P95 ms | 工具请求/执行 | 检索 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| naive_rag | 30/37 | 76,802 | 777 | 0 | 77,579 | 2,096.7 | 3054.6 / 2622.1 / 5297.6 | 0 / 0 | 37 |
| advanced_rag | 27/37 | 76,402 | 777 | 200,505 | 277,684 | 7,505.0 | 3417.9 / 2982.4 / 6425.3 | 0 / 0 | 37 |
| single_agent | 28/37 | 122,828 | 639 | 192,220 | 315,687 | 8,532.1 | 4941.6 / 4887.9 / 6909.2 | 36 / 36 | 36 |
| agentic_rag | 26/37 | 476,586 | 1,072 | 317,658 | 795,316 | 21,495.0 | 10111.8 / 10094.8 / 19096.3 | 65 / 60 | 60 |

系统总 Token = LLM `*_total` 阶段键之和 + `query_embedding` + `rerank`，不重复累计 prompt/completion 子项；Judge 用量独立。single_agent token availability 原始为空，覆盖率按 0% 记录。

## 人工复核与失败案例摘要（strict 均不变）

| 记录 | 自动 Answer Score | 人工建议 Score | Strict | 意见要点 |
| --- | ---: | ---: | --- | --- |
| naive_rag / EV-0057 | 0.25 | 0.25 | false | 严格失败不变；移除严重事实错误标记，区分能力不足与事实幻觉 |
| naive_rag / EV-0054 | 0.75 | 0.75 | false | 维持失败；遗漏 ADM-004 统一申请渠道，否定范围过宽 |
| naive_rag / EV-0004 | 0.60 | 0.60 | false | 维持失败；缺少培训期限及试用期休假权利，制度过度概括 |
| advanced_rag / EV-0076 | 0.0 | 1.0 | false | 内容得分建议 1.0；实际角色工具与必要证据未满足，严格失败不变；保留 judge_error 与成本 unknown |
| advanced_rag / EV-0075 | 1.0 | 0.75 | false | P1-P3 范围不能证明实际职级 P1；条件化事实认可；缺职级属能力限制；引用有效性单独检查 |
| advanced_rag / EV-0034 | 0.75 | 0.75 | false | 维持失败；遗漏部门负责人初审，“唯一起始依据”不等于“唯一依据” |
| advanced_rag / EV-0045 | 0.0 | 0.0 | false | 维持失败；缺业务数据但住宿标准有检索证据，不应判事实本身为幻觉；引用问题独立记录 |
| single_agent / EV-0054 | 1.0 | 1.0 | true | 维持通过；“陪同到前台”属于轻微附加表述偏差 |
| single_agent / EV-0004 | 0.80 | 0.80 | false | 维持失败；培训期限遗漏，证据不足说明不宜判虚构政策 |
| agentic_rag / EV-0057 | 1.0 | 1.0 | true | 维持通过；FIN-005 发票类型章节支持电子发票原始文件要求，移除人工复核 unsupported_claim |
| agentic_rag / EV-0037 | 0.2 | 0.0 | false | 仅编号不能满足费用类别事实；回答与业务记录直接矛盾，保留严重事实错误，严格失败不变 |

- 人工辅助得分仅审计，不混入自动指标；11 条 strict 不变。
- 9 条严格失败与 2 条 strict true（single EV-0054、agentic EV-0057）分别保留；已发现的确定性评分误判/Judge 误报与 judge_error 保留，不因 Test 结果修改评分器或 Prompt。
- 逐条人工复核记录和运行/评分 JSONL 大文件未随公开仓库分发；核心失败案例与限制保留在 `docs/evaluation_report.md` 与 `docs/scoring_protocol.md`。

## 限制与冻结声明

- 正式结果为冻结系统的单次留出集 Test 实验，不宣称完全盲测或统计显著提升。
- 每个任务仅执行一次，存在模型与网络波动；Judge 与被测模型相同。
- 小样本权限通过率不能证明全面安全；Common 与 End-to-end 分母不同。
- 不修改 Gold、核心系统、评分协议、Prompt、制度、业务数据、Chunk 或索引；不根据 Test 结果调整系统。
- **冻结**：后续不再根据 Test 结果修改评分 Prompt、工具等价规则、评分口径、指标定义或核心系统。
