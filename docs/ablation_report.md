# EnterpriseAgent Dev 消融实验报告

本报告对应 Dev 30 题 × V0–V4 共 150 条已完成运行与冻结评分（`phase4.2.3-scoring-v3` + Judge v3）。原始运行/评分大文件未随公开仓库分发，仓库保留冻结指标、失败案例摘要、结论与 SVG 图表。

- **结果边界**：本次仅为 30 道 Dev 样本的单次消融实验；80% 是本次 Dev 各配置的 Strict Task Success 实测值，不是优化版本在独立 Test 上的准确率，冻结 Test 70 题未重新运行。
- **Token 口径**：LLM Token 包含所有在线阶段（Adaptive Router、RAG/Agent、Single route/fallback、Verifier 与 Repair）；离线 Judge Token 独立统计、不计入系统 Token。Token 可用性覆盖率 V0 100.0%、V1 96.5%、V2 96.5%、V3 97.1%、V4 97.3%；缺失主要来自 Single `route_native_total`（V1–V4）与 V3 `route_fallback_total` 未提供可用性标记，按缺失保留而非伪造为 0。

## 关键结果（End-to-end / 30 题每组）

| 配置 | 系统 | Strict | Answer Mean | Answer Micro | Evidence Recall | Citation Precision | Citation Coverage | Exact Tool Sel/Arg | Functional Tool | Turn / Session | Permission / Unauth | Mean / P95 ms | LLM Tokens | Emb / Rerank | Exec / Retr / Skip | Budget | Unsup / Crit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | agentic_rag | 63.3% | 0.849 | 0.864 | 100.0% | 80.6% | 91.7% | 100.0%/92.9% | 100.0% | 66.7%/33.3% | 100.0%/0.0% | 9,332.6 / 17,023.0 | 324,844 | 616 / 179,713 | 59/35 / skip 3 | 2 | 0/0 |
| V1 | adaptive_agent | 80.0% | 0.946 | 0.936 | 99.3% | 85.5% | 78.5% | 100.0%/100.0% | 100.0% | 83.3%/66.7% | 100.0%/0.0% | 6,876.9 / 17,050.9 | 160,686 | 533 / 50,014 | 31/26 / skip 0 | 0 | 1/0 |
| V2 | adaptive_agent | 80.0% | 0.916 | 0.927 | 100.0% | 80.8% | 79.2% | 100.0%/100.0% | 100.0% | 83.3%/66.7% | 100.0%/0.0% | 7,279.2 / 18,074.9 | 169,296 | 533 / 51,432 | 32/25 / skip 0 | 0 | 1/0 |
| V3 | adaptive_agent | 73.3% | 0.913 | 0.927 | 99.3% | 83.8% | 78.5% | 100.0%/100.0% | 100.0% | 83.3%/66.7% | 100.0%/0.0% | 11,798.8 / 29,886.7 | 239,257 | 512 / 51,951 | 31/25 / skip 1 | 0 | 0/0 |
| V4 | adaptive_agent | 80.0% | 0.931 | 0.927 | 95.8% | 79.0% | 79.2% | 89.3%/89.3% | 96.4% | 100.0%/100.0% | 100.0%/0.0% | 11,590.2 / 33,229.4 | 227,989 | 451 / 40,277 | 26/23 / skip 3 | 0 | 1/0 |

图表：`docs/figures/ablation/ablation_strict_success.svg`、`ablation_latency.svg`、`ablation_llm_tokens.svg`、`ablation_tools_retrieval.svg`、`ablation_module_events.svg`。

## 配对与模块结论

| 比较 | Overall (Δpp｜lat%｜tok%｜S→F/F→S) | Common | Multi-hop | Tool-call | Multi-turn |
| --- | --- | --- | --- | --- | --- |
| V1_vs_V0 | +16.7 pp｜-26.31%｜-50.53%｜2→失败/7→成功 | +26.7 pp｜-51.05%｜-79.54%｜0→失败/4→成功 | -16.7 pp｜10.7%｜11.78%｜2→失败/1→成功 | +25.0 pp｜-39.0%｜-53.78%｜0→失败/1→成功 | +33.3 pp｜-25.72%｜-31.96%｜0→失败/1→成功 |
| V2_vs_V1 | +0.0 pp｜5.85%｜5.36%｜2→失败/2→成功 | -13.3 pp｜30.09%｜43.89%｜2→失败/0→成功 | +33.3 pp｜-10.27%｜-10.26%｜0→失败/2→成功 | +0.0 pp｜20.95%｜4.09%｜0→失败/0→成功 | +0.0 pp｜-5.43%｜-1.41%｜0→失败/0→成功 |
| V3_vs_V2 | -6.7 pp｜62.09%｜41.32%｜4→失败/2→成功 | -6.7 pp｜62.3%｜54.0%｜2→失败/1→成功 | -16.7 pp｜55.39%｜32.73%｜2→失败/1→成功 | +0.0 pp｜110.46%｜48.2%｜0→失败/0→成功 | +0.0 pp｜41.99%｜31.34%｜0→失败/0→成功 |
| V4_vs_V3 | +6.7 pp｜-1.77%｜-4.71%｜2→失败/4→成功 | +6.7 pp｜-25.62%｜-27.24%｜1→失败/2→成功 | +0.0 pp｜30.32%｜10.44%｜1→失败/1→成功 | +0.0 pp｜-18.99%｜2.45%｜0→失败/0→成功 | +33.3 pp｜6.86%｜16.42%｜0→失败/1→成功 |
| V4_vs_V0 | +16.7 pp｜24.19%｜-29.82%｜2→失败/7→成功 | +13.3 pp｜-23.13%｜-67.01%｜0→失败/2→成功 | +0.0 pp｜101.16%｜47.06%｜2→失败/2→成功 | +25.0 pp｜25.78%｜-26.95%｜0→失败/1→成功 | +66.7 pp｜6.59%｜2.57%｜0→失败/2→成功 |

- **Adaptive (V1 vs V0)**：严格成功率 +16.7pp，平均延迟 -26.3%，平均 LLM Token -50.5%；Common 延迟 -51.1%、Token -79.5%。多跳有退化（-16.7pp，EV-0016/EV-0094），多轮 +33.3pp。
- **Termination (V2 vs V1)**：整体成功率持平，延迟 +5.9%、Token +5.4%；本组早停触发 0、抑制检索 0，V4 仅 1 次 no_new_evidence；本次未显示稳定收益。
- **Verifier (V3 vs V2)**：成功率 -6.7pp，延迟 +62.1%、Token +41.3%；26 次 Verifier 调用全部 passed（7 轮 skipped），0 blocked/error/repair；V4 27 次调用含 1 次 repaired（EV-0027），但离线 Judge 仍标 unsupported_claim，不能替代离线正确性标签。
- **Planning + Context (V4 vs V3)**：成功率 +6.7pp、延迟 -1.8%、Token -4.7%；多轮 +33.3pp（EV-0040 修复），但 EV-0093 上下文误澄清、EV-0094 工具不匹配造成 2 题成功转失败；V4 规划抑制 3 次无关调用（EV-0094），上下文继承 3 轮（EV-0040/EV-0070/EV-0020），解析延迟合计 4.08ms。
- **V4 vs V0**：成功率 +16.7pp、延迟 +24.2%、LLM Token -29.8%；多轮 +66.7pp、工具 +25.0%；多跳延迟 +101.2%、Token +47.1%。

- **EV-0070**：五组 `get_expense_claims(limit=3)` 均正确传递；V0 严格失败来自冻结评分首轮关键点短语匹配，非数量扩大。**EV-0016**：V1/V3/V4 仍存在答案/证据完整性退化，V0/V2 严格成功；历史退化结果保留，未针对样本编号设规则。

## 默认配置建议

- **产品默认配置（高效模式）**：推荐 V1 Adaptive Routing（仅路由）作为产品默认配置；Verifier 的高延迟/Token 与本次无严格增益、Termination 无稳定早停收益，不作为默认强开；Planning/Context 适合多轮场景，但需先处理 EV-0093 类误澄清与 EV-0094 工具选择退化。
- **增强验证模式（V4）**：V4 在本 Dev 中 Strict 80.0% 与 V1 相同，**不宣称其准确率更高**；仅建议用于可接受额外延迟/Token 开销、且保留离线评分与人工复核的高风险流程；监控在线 `passed` 与离线 Judge 差异，不将 Verifier 结果当正确性标签。
- **实验限制保留**：Termination 在本组未实际触发提前终止/检索抑制（V4 仅 1 次 `no_new_evidence`）；Verifier 开销较高（V3 延迟 +62.1%/Token +41.3%，V4 1 次修复但仍被离线 Judge 标 unsupported_claim）；Planning/Context 存在 EV-0093 误澄清与 EV-0094 工具不匹配退化。

## 产物与限制

- 图表：`docs/figures/ablation/` 5 张 SVG（strict success、latency、LLM tokens、tools/retrieval、module events）；原始运行/评分产物（含失败案例逐条 JSONL 与实验 manifest）未随公开仓库分发。
- 限制：仅 Dev 单次运行（30 题/组），未重跑 Test；非统计显著性结论；V1→V4 是累积配置，不能拆分独立因果效应；未修改核心 Agent、Gold、评分器、Judge Prompt、原始数据/索引。
