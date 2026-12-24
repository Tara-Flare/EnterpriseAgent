# 本地部署

[返回项目首页](../README.md)

在完整项目根目录运行。以下步骤面向 Linux、Python 3.11、uv 和 Docker Compose。先完成 Markdown 问答，再按需加入 PDF、Excel 和 Word。在线建索引和问答会产生模型调用费用。

## 1. 配置环境

```bash
test -f .env || cp .env.example .env
chmod 600 .env
uv sync --locked --extra document-processing
```

仅使用 Markdown 时可改用 `uv sync --locked`。编辑本地 `.env`，不要提交凭据。

| 配置项 | 如何填写 |
| --- | --- |
| LLM_API_KEY、LLM_BASE_URL、LLM_MODEL | 提供支持工具调用和严格 JSON Schema 的 OpenAI 兼容模型 |
| DASHSCOPE_API_KEY、DASHSCOPE_BASE_URL | 使用与账户地域匹配的服务地址和密钥。向量模型为 text-embedding-v4，维度 1024 |
| RERANK_API_KEY、RERANK_BASE_URL | 如共用 DashScope 配置可留空。重排使用 qwen3-rerank |
| MYSQL_INIT_PASSWORD、MYSQL_APP_PASSWORD、QDRANT_API_KEY | 为本地独立实例设置不同的随机值 |
| API_TOKENS | 用 JSON 对象将独立随机令牌映射到员工编号，例如 `{"<替换为随机值A>":"E0002","<替换为随机值B>":"E0011","<替换为随机值C>":"E0080"}`。登录时输入对应令牌 |
| KNOWLEDGE_SOURCE | 首次运行使用 markdown |

## 2. 初始化模拟数据

确认 MySQL 指向本地独立实例 13306，库名为 `enterpriseagent_showcase`。初始化需要建表和导入权限，日常查询使用只读账号。

```bash
uv run --locked python scripts/generate_structured_data.py
uv run --locked python scripts/validate_structured_data.py
docker compose -f docker-compose.mysql.yml up -d
docker compose -f docker-compose.mysql.yml ps
```

等待 MySQL 显示 healthy，再运行初始化。示例包括 100 名员工、100 条年假余额、300 条请假记录、500 条报销记录和 500 条审批记录。

```bash
uv run --locked python scripts/init_mysql.py
uv run --locked python scripts/build_chunks.py
docker compose up -d
curl -fsS http://127.0.0.1:16333/readyz
```

## 3. 构建 Markdown 索引

先确认 Qdrant 已就绪，且目标为独立的本地实例 16333。以下沿用项目提供的重建命令，**仅适用于全新空实例**。`--recreate` 会重建目标集合。若已有可用索引，请跳过该命令，避免覆盖数据或重复计费。

```bash
uv run --locked python scripts/build_chunk_index.py --strategy markdown --recreate
```

示例库的 Markdown 结构化切分产生 138 个片段。默认运行无需另建 Fixed 索引。

## 4. 按需启用多格式联合检索

以下命令处理 2 份 PDF、2 份 XLSX 和 2 份 DOCX。扫描版 PDF 仅供额外 OCR 验证。首次运行可能下载模型，CPU 解析 PDF 可能需要数十分钟。

```bash
uv run --locked --extra document-processing python scripts/build_multiformat_kb.py --stage parse
uv run --locked --extra document-processing python scripts/build_multiformat_kb.py --stage chunk
uv run --locked --extra document-processing python scripts/build_multiformat_kb.py --stage index
```

核对 6 个文件合计 35 个片段。扫描版 PDF 不参与上述构建；如需运行扫描版 OCR 测试，请用 `scripts/parse_document.py` 将其单独解析到 `data/document_samples/generated/parsed/pdf_scanned/`。用下面的值替换 `.env` 中同名配置，确保每个键只出现一次。`RAG_MAX_CONTEXT_CHARS=12000` 可容纳更多来源证据，适用于多份制度与业务记录联合核对；模板默认为 6000。

```dotenv
KNOWLEDGE_SOURCE=markdown+docling
DOCLING_COLLECTION_NAME=enterprise_chunks_docling_build_v1
RAG_MAX_CONTEXT_CHARS=12000
DOCLING_CHUNK_FILES=data/document_samples/generated/chunks/pdf_text/FIN-001_travel_policy.jsonl,data/document_samples/generated/chunks/xlsx/FIN-001_travel_standards.jsonl,data/document_samples/generated/chunks/docx/HR-003_leave_policy.jsonl,data/document_samples/generated/chunks/pdf_text/ADM-005_contract_policy.jsonl,data/document_samples/generated/chunks/docx/FIN-002_reimbursement_policy.jsonl,data/document_samples/generated/chunks/xlsx/HR-001_job_level.jsonl
```

## 5. 启动和验证

```bash
./scripts/start_demo.sh
./scripts/status_demo.sh
curl -fsS http://127.0.0.1:18010/health
```

默认端口为 FastAPI `18010`、Streamlit `18501`，可在 `.env` 中通过 `API_PORT` 和 `UI_PORT` 覆盖。打开 [对话页](http://127.0.0.1:18501)，登录并刷新就绪状态。先查本人年假，再问杭州住宿标准。若启用了多格式检索，展开参考来源查看实际命中的文件。不同运行可能引用不同格式。

- 出现 401 时检查令牌映射和员工状态。手动启动 UI 时显式指定 `API_BASE_URL=http://127.0.0.1:18010`。
- 健康检查成功仅表示服务在运行。登录后还应检查 MySQL、Qdrant 及模型配置，并完成一次实际问答。
- 引用 ID 默认保存在进程内 3600 秒。过期或服务重启后需要重新提问获取新引用。

结束演示时单独运行以下命令停止 API 和 UI。

```bash
./scripts/stop_demo.sh
```

## 6. 测试与可选持久化

建议停止演示服务后运行测试，避免端口冲突。MySQL 集成测试仅在测试进程显式提供 `MYSQL_APP_PASSWORD` 等数据库配置时执行，测试不读取 `.env`；写入型初始化测试还需设置 `RUN_MYSQL_WRITE_TESTS=1`，仅应在独立专用测试库上启用。部分 Docling 集成测试需要先运行步骤 4 生成解析文件；扫描版 OCR 测试需要单独解析的扫描版产物。缺少条件时请查看跳过原因。

```bash
env -u PYTHONPATH uv run --locked --extra document-processing pytest -q -rs
uv run --locked ruff check src tests scripts
uv lock --check
uv build
```

默认无需 PostgreSQL。如需持久化，配置 `AGENT_CHECKPOINT_BACKEND=postgres`、`AGENT_SESSION_REPOSITORY_BACKEND=postgres` 和 `POSTGRES_DSN`，再运行 `scripts/` 下的 `init_agent_checkpoint.py`、`init_agent_sessions.py` 和 `init_agent_executions.py`。引用预览登记表仍在进程内。

## 7. 从笔记本访问远程 Linux 服务

服务在远程机器运行时，在笔记本终端执行以下命令。将最后一个参数替换为实际 SSH 主机别名或用户名与主机地址，保持终端连接。

```bash
ssh -N -L 18501:127.0.0.1:18501 -L 18010:127.0.0.1:18010 user@host
```

在笔记本浏览器打开 [对话页](http://127.0.0.1:18501)。输入当前部署的令牌原值，无需添加 Bearer 前缀。若同时运行多个实例，请核对端口和令牌来自同一实例。

登录成功后，按照[演示指南](demo.md)体验多轮问答、报销核对和权限对照。
