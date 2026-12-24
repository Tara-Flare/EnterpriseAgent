# 多格式企业文档样例

本目录包含用于多格式解析、结构感知切分与引用预览的模拟企业文档（内容来自 `data/documents/` 中的虚拟制度）。

## 主验证文件（6 份）

- `FIN-001_travel_policy.pdf`：文本型 PDF，含住宿标准与审批表格。
- `FIN-001_travel_standards.xlsx`：含“住宿标准”“出差审批”“说明”三个工作表。
- `HR-003_leave_policy.docx`：含标题层级、段落、列表与考勤规则表格。
- `ADM-005_contract_policy.pdf`：仅允许 manager/admin 访问。
- `FIN-002_reimbursement_policy.docx`：日常费用报销制度。
- `HR-001_job_level.xlsx`：职级划分与职级应用工作簿。

## 可选 OCR 对照

- `FIN-001_travel_policy_scanned.pdf`：无文字层的扫描版 PDF，用于中文 OCR 验证；不参与 6 份主验证文件。

## 构建

解析产物与 Chunk 输出到 `data/document_samples/generated/`（已 Git 忽略），可通过统一脚本生成：

```bash
env -u PYTHONPATH uv run --locked --extra document-processing \
  python scripts/build_multiformat_kb.py --stage parse
env -u PYTHONPATH uv run --locked --extra document-processing \
  python scripts/build_multiformat_kb.py --stage chunk
```

`metadata_manifest.json` 提供物理来源与正式 Markdown 元数据的可信映射；样例不覆盖原有 25 份 Markdown 知识库。
