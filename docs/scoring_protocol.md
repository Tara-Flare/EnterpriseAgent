# EnterpriseAgent 评分规则冻结协议

## 冻结版本

- 评分规则版本：`phase4.2.3-scoring-v3`
- 指标版本：`phase4.2.3-metrics-v1`
- Judge Prompt 版本：`phase4.2.3-judge-v3`
- Judge Prompt SHA256：`72593e72e0065201e747d7e3f006c2200ffb43f27be88da708d949d9396ed568`
- Judge 模型：`deepseek-v4-1-flash-261017`（与部分被测系统相同）
- Judge 参数：`temperature=0.0`、`max_tokens=6144`、SDK 配置重试上限 `2`、连续错误停止阈值 `2`
- Gold 冻结哈希：
  - manifest SHA256：`0c67b432b8c9752f24c86e0f8d79ea5e181b97295ab2dc98d69397f91f85e3d3`
  - dataset SHA256：`e23d8a5103dbc8cd6a3e5b8eb688718947e8f9a8119f42a34eceecb1c45b3faf`
- 原始运行/评分产物（Git 忽略，未随公开仓库分发）保留冻结版本哈希；评分只读取既有运行结果，不重新执行被测系统。

## 确定性评分

- 状态准确性：实际状态命中 Gold `expected_statuses`；`not_applicable` 与执行错误不记成功。
- 事实锚点规则只处理 ID、日期、金额/数量及邻近实体、明确状态与确定的否定/记录缺失边界；无法可靠判断的纯语义事实保持 `uncertain`，交由 Judge 或人工复核。
- 确定性明确的错误不被 Judge 覆盖（Judge 只接收 `uncertain` 关键点）。
- 严格任务成功率分母为全部计划任务；条件成功率另列实际执行与原生支持分母。
- `not_applicable` 任务不调用 Judge，不伪造系统输出。

## Judge v3 通用规则

- 以语义等价为准；`未找到记录/不存在/无法确认` 类关键点在未虚构数值时按语义判断，不强制逐字复述限定语。
- 标准答案/关键点未列出的事实，如实际授权证据支持，不属于 `unsupported_claim`。
- 真实系统能力限制说明不属于企业制度事实幻觉。
- 检查额外事实真实性，不因必要关键点全部正确而跳过 `unsupported_claims`/`critical_errors` 检查。
- 用户未明确询问的边界免责声明允许语义满足，不强制复述；用户明确询问付款、完整合规等事项时必须回答对应事实。
- 关键点包含多个独立组成部分或明确分类时，遗漏组成部分不得判 `correct`，明确缺失判 `missing`。
- 不得根据 `sample_id` 设置特殊规则；不得把未执行/被拒绝工具结果或 Gold 内容当作实际证据。

## 证据上下文

`_evidence_text()` 统一提取实际授权证据：

- 引用与检索 Chunk 内容（含多轮各轮次真实证据）
- 顶层 `tool_result`
- `raw_result.business_evidence` 中状态为 `success/ok` 的 `result`
- `business_evidence.computed` 汇总与约束字段
- `business_sources` 成功来源元数据

排除 `permission_denied`/错误/未执行工具以及 Gold 反推数据。对大量记录按问题/关键点实体优先保留目标记录；无法完整放入上下文时明确标记证据截断，不把缺失直接视为幻觉。

## 工具评分

- 保留 **Exact Tool Match**：`selection_accuracy`、`argument_accuracy`、`selection_correct`。
- 新增 **Functional Tool Success**：`functional_accuracy`、`functional_success` 与 `functional_matches`。
- 仅在合法成功调用返回正确目标记录及必要业务字段并满足任务条件时认可替代路径；`get_approval_status` 不会与 `get_expense_claims` 无条件等价。
- 严格任务成功使用功能等价结果，但原始 Exact 指标与实际轨迹完整保留。

## 指标口径

- `answer_score_mean`、`evidence_required_recall`、`evidence_hit_rate`、`citation_precision`、`citation_coverage`、工具指标：样本级宏平均。
- `answer_score_micro`：必要关键点级微平均，`uncertain` 计入分母但不计正确。
- Turn Status Accuracy / Turn Task Success Rate：分母为已完成多轮会话的预期用户轮次总数；Session Success Rate 分母为会话数。
- Judge 用量独立统计，不计入被测系统 Token；失败/未知重试成本标记 `unknown`。

## 冻结声明

- 本协议固定评分规则版本 `phase4.2.3-scoring-v3`、指标版本 `phase4.2.3-metrics-v1` 与 Judge Prompt 版本 `phase4.2.3-judge-v3`。
- 后续 Test 仅用于测量，不再根据 Test 结果修改评分 Prompt、工具等价规则、评分口径或核心系统。
- 公开快照不随仓库分发大型运行/评分产物；冻结指标、失败案例摘要、限制与复现命令保留在实验报告与摘要文档中。
