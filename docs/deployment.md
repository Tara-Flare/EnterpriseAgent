# EnterpriseAgent 部署与统一启停指南

## 1. 系统架构

```text
Browser / Streamlit UI (127.0.0.1:8501)
   │ 仅 HTTPX（/api/v1/me, /modes, /sessions, /chat）
   ▼
FastAPI 后端 (127.0.0.1:8010)
   ├─ Bearer API_TOKENS -> 员工编号 -> MySQL 可信身份（load_user_context）
   ├─ 固定产品模式：efficient(V1) / verified(V4 增强验证) / agentic(原始 Agentic)
   ├─ 进程内会话：随机 session_id、owner/mode 绑定、串行锁、TTL/容量
   ├─ Adaptive Routing -> Naive/Advanced RAG / Single Agent / Agentic RAG
   ├─ Evidence Termination / Evidence Verifier v1.1 / Planning / Context Resolution
   ├─ 只读业务工具 + 文档 ACL/权限校验（MySQL 只读连接按请求创建/关闭）
   └─ LazyRAG -> Qdrant(6333) + DashScope Embedding + qwen3-rerank + LLM API
```

- 前端不访问 MySQL、Qdrant 或 LLM；所有业务与知识请求都经由 FastAPI。
- 复用既有 MySQL 业务数据、Qdrant 两个 Collection 与现有向量索引，不重新生成数据或重建索引。
- 评估与消融结论保持冻结；后续住宿晚数/总上限上下文修复与在线 Verifier v1.1 属于产品缺陷修复，不改变历史实验结果，也不宣称新的独立泛化收益。

## 2. 技术栈

- Python 3.11、`uv` 锁定依赖（`uv sync --locked` / `uv run --locked`）。
- FastAPI + Uvicorn（单 worker）、Streamlit、HTTPX、Pydantic v2。
- LangGraph、OpenAI SDK（DashScope/兼容模型）、MySQL（PyMySQL 只读）、Qdrant、BM25/Embedding/Rerank。
- 当前无 Redis、Celery、Kubernetes、WebSocket 或生产级认证组件。

## 3. 环境检查

检查现有依赖，不修改系统服务、防火墙、Docker 网络或其他用户进程：

- MySQL：`127.0.0.1:3306` 监听；应用只读账户与业务数据已配置（`MYSQL_APP_PASSWORD` 存在）。
- Qdrant：`127.0.0.1:6333` 监听；直接复用现有 `enterprise_chunks_fixed_v1` / `enterprise_chunks_markdown_v1`。
- LLM：`deepseek-v4-1-flash-261017`；Embedding：`text-embedding-v4`；Reranker：`qwen3-rerank`（`RERANK_API_KEY` 未单独配置时按既有逻辑回退 DashScope）。
- `API_TOKENS` 已配置；真实演示使用服务端映射的本地演示 token，不写入仓库、不输出到终端。
- `uv` 锁定环境可用；启动脚本通过 `uv run --locked python` 解析实际解释器。

以上检查只读取状态/健康接口，不重建数据、不修改数据库、不重建 Qdrant 索引。

新环境初始化命令（已有 MySQL/Qdrant 数据与索引时无需重复执行）：

```bash
uv sync --locked
cp .env.example .env   # 填写模型、DashScope、MySQL、Qdrant 与 API_TOKENS
docker compose -f docker-compose.mysql.yml up -d
docker compose up -d
uv run --locked python -m scripts.init_mysql
# 可选：仅在需要重建 Chunk / Qdrant 索引时执行（需要 Embedding API）
uv run --locked python -m scripts.build_chunks
uv run --locked python -m scripts.build_chunk_index
```

## 4. 统一启停脚本

新增：`scripts/start_demo.sh`、`scripts/stop_demo.sh`、`scripts/status_demo.sh`（公共函数在 `scripts/demo_common.sh`）。

默认配置：

- FastAPI：`API_HOST=127.0.0.1`、`API_PORT=8010`
- Streamlit：`UI_HOST=127.0.0.1`、`UI_PORT=8501`
- 运行目录：`logs/demo/`，写入 `api.pid`、`ui.pid`、`api.log`、`ui.log`（已加入 `.gitignore`）
- 启动超时：`DEMO_START_TIMEOUT=60`；停止等待：`DEMO_STOP_TIMEOUT=10`

配置优先级：环境变量 > `.env` > 默认值。可修改端口示例：

```bash
# 默认启动（FastAPI 8010，Streamlit 8501，前端自动连接 API_PORT）
./scripts/start_demo.sh

# 查看状态与健康检查
./scripts/status_demo.sh

# 停止本项目拥有的进程（不停止其他用户进程）
./scripts/stop_demo.sh

# 自定义端口（前端 API_BASE_URL 自动派生为 http://127.0.0.1:8012）
API_PORT=8012 UI_PORT=8502 ./scripts/start_demo.sh
API_PORT=8012 UI_PORT=8502 ./scripts/status_demo.sh
API_PORT=8012 UI_PORT=8502 ./scripts/stop_demo.sh
```

脚本安全行为：

- 使用 `uv run --locked python` 解析锁定环境中的解释器，后台启动 `scripts/run_api.py` 与 Streamlit 应用。
- 启动前检查端口占用；重复启动时检测 PID/进程归属并跳过已有服务，端口配置不一致时拒绝重复启动并提示先停止。
- 通过 PID 文件及 `/proc/<pid>/cmdline` 校验进程是否属于本项目对应脚本/应用；`stop_demo.sh` 只停止归属明确的进程，拒绝停止无关 PID。
- 通过 `http://127.0.0.1:<API_PORT>/health` 与 `http://127.0.0.1:<UI_PORT>/_stcore/health` 等待健康检查。
- 启动失败（健康检查超时等）时安全清理本次创建的进程和 PID 文件，不影响启动前已存在的服务。
- 启停/停止使用运行时 `flock` 串行锁；并发启动只有一个实例真正创建服务，另一个等待后复用已有服务，不创建重复进程。
- `.env` 仅按固定键逐行读取，不 `source`/`eval` 配置内容；host/port 严格字符/范围校验；不输出 API Key、数据库密码或 Bearer 凭证；默认仅绑定 `127.0.0.1`。

### 手动独立启动（备用）

```bash
# 1) 配置环境：.env 可参考 .env.example；API_TOKENS 仅在本机配置，不提交 Git
uv sync --locked
# 2) FastAPI（统一演示默认 8010；直接运行 run_api.py 时需显式指定端口）
uv run --locked python scripts/run_api.py --host 127.0.0.1 --port 8010
# 3) Streamlit（API_BASE_URL 必须指向实际 API 端口）
API_BASE_URL=http://127.0.0.1:8010 uv run --locked python scripts/run_ui.py --host 127.0.0.1 --port 8501
```

## 5. VS Code Remote SSH 端口转发

服务仅监听共享服务器本机地址，不默认开放公网：

1. VS Code 连接 Remote SSH 主机并打开本项目。
2. 在 Ports 面板 Forward `8501`（Streamlit）；如需访问 API 文档再转发 `8010`。
3. 本地浏览器访问 `http://127.0.0.1:8501`；API OpenAPI 为 `http://127.0.0.1:8010/docs`。
4. 不要将 `API_HOST`/`UI_HOST` 改为公网地址，不要修改服务器防火墙或其他用户进程。

## 6. 推荐演示问题

- 制度快速问答（efficient）：`请说明《差旅费用管理制度》中“金额计算规则”的主要内容。`
- 本人业务查询（efficient）：`查询我的2026年年假余额。`
- 两轮住宿总上限（verified，E0002）：
  1. `根据我的实际职级，计算我去上海出差3晚的住宿报销上限。`（P1，400 元/晚，3 晚总上限 1200 元）
  2. `如果换成杭州呢？`（继承 3 晚与实际职级，杭州 P1 300 元/晚，3 晚总上限 900 元）
- 越权拒绝：E0002 询问 `帮我查询员工E0094的2026年年假余额。` -> HTTP 200，业务状态 `permission_denied`。
- 无答案拒答：`公司是否为员工提供免费晚餐？` -> `insufficient_evidence`（按实际模式/路由返回）。
- 合法审批查询（切换 E0014 财务身份）：`帮我查一下报销 EXP-0028 的审批记录和审批状态。`（pending、申报 4649.47 元、批准 0.00 元；工具调用 1 次）。
- 实验结果 Tab：查看冻结 Test 四系统、Common 对比、V0–V4 消融表格与延迟/Token 图表。

## 7. 三种运行模式

| 模式 | 前端/API 固定配置 | 适用场景 |
| --- | --- | --- |
| `efficient`（默认） | Adaptive Routing + naive，Termination/Verifier/Planning/Context 关闭（V1） | 日常问答与业务查询，推荐产品默认 |
| `verified` | Adaptive Routing + Termination + Verifier v1.1 + Planning + Context（V4） | 增强验证；开销较高，不保证准确率更高 |
| `agentic` | 原始 Agentic 执行链路，所有新增优化关闭 | 技术展示/对照 |

客户端只能选择模式名称，不能修改内部安全开关；前端不会根据模式切换修改后端既有会话，切换模式会新建会话。

## 8. 正式基线与消融实验结论

- 原始四系统正式 Test（`test-e2e-v1`，70 题/系统）：Naive 30/70=42.9%，Advanced 27/70=38.6%，Single 40/70=57.1%，Agentic 51/70=72.9%；Common（37 题）Naive 30/37=81.1%、Agentic 26/37=70.3%。
- Dev 五组消融（30 题/组，单次）：V0 63.3%、V1 80.0%、V2 80.0%、V3 73.3%、V4 80.0%；推荐 V1 Adaptive Routing 为默认；V4 为增强验证模式，不宣称准确率更高。详见 `docs/ablation_report.md`。
- **V1 的 80.0%（24/30）是 Dev 单次消融结果，不是优化后独立 Test 准确率**；优化版本尚未进行独立留出 Test 泛化评估。历史结果未修改。

## 9. 常见故障排查

- `FastAPI 端口已被占用`：检查 `API_PORT` 是否被其他进程占用；共享服务器上不停止他人进程，改用其他端口（如 `API_PORT=8012`）。`status_demo.sh` 会区分未运行与端口被其他进程占用。
- `Streamlit 健康检查失败`：查看 `logs/demo/ui.log`；常见原因是 `API_BASE_URL` 与 API 端口不一致、`API_TOKENS` 未配置或端口冲突。使用统一脚本时会自动设置 `API_BASE_URL=http://127.0.0.1:<API_PORT>`。
- 登录 401：确认本机 `.env`/环境中的 `API_TOKENS` 存在对应演示 token，并在前端密码框输入相同 token；不要把 token 写入代码或提交 Git。
- 401/403 业务权限：确认员工身份与业务记录归属；权限由数据库/业务工具校验，前端不能声明角色/部门/员工编号。
- 会话 404：服务重启或会话 TTL 过期会丢失进程内会话；前端会清空本地历史并提示新建对话，不会伪造历史上下文。
- 数据库/Qdrant/LLM 不可用：检查现有 MySQL(3306)、Qdrant(6333) 服务与 `.env` 配置；本阶段不重建数据/索引，不修改 Docker 网络。
- 日志与 PID：默认位于 `logs/demo/`，已 Git 忽略；启动失败只清理本次创建的进程；不要手工删除其他用户的 PID 文件或进程。

## 10. 项目限制

- Bearer `API_TOKENS` 是演示级认证，不是生产级认证；仅绑定 `127.0.0.1` 并通过 Remote SSH 转发。
- 会话保存在 FastAPI 单进程内存中，服务重启丢失；单 worker，不做分布式会话/共享缓存。
- 不引入 Redis、Celery、Kubernetes、Prometheus、WebSocket、伪流式或 Streamlit 以外前端框架。
- 优化后版本（V1/V4）尚无独立留出 Test 泛化评估；Dev 80% 不作为 Test 准确率宣传；单次实验不证明统计显著性。
- 人工浏览器验收 12 项演示功能已通过；5 张真实演示截图位于 `assets/screenshots/`，可见会话标识已遮挡，不虚构运行截图。
- 核心算法、Gold、冻结评分协议、Judge Prompt、制度/业务数据、Chunk 与索引保持不变；公开快照仅将 Chunk 的 `source_path` 规范化为相对路径，Chunk ID/正文/数量不变。

## 11. 部署验证记录

- 环境检查：MySQL 3306、Qdrant 6333 监听；LLM/Embedding/Reranker/API_TOKENS/锁定 uv 环境配置存在；复用现有数据和索引。
- 统一启动（默认 8010/8501）：`start_demo.sh` 启动 API 与 Streamlit，健康检查通过（含 Streamlit 首页 HTTP 200）；`status_demo.sh` 显示两者运行中且健康；重复执行 `start_demo.sh` 识别已有 PID/端口，不创建重复服务。
- 并发启动：两个 `start_demo.sh` 同时执行时通过 `flock` 串行，仅一套服务被创建，另一执行复用已有 PID/端口，未产生重复服务。
- 配置安全：非法 host/port 被拒绝且不写入 PID；`.env` 配置按键读取不执行；停止脚本验证 `/proc/<pid>/cmdline` 归属，复用 PID/无关进程被拒绝/跳过。
- 真实请求：E0002 `/api/v1/me` 正确；创建 efficient 会话并发送“查询我的2026年年假余额。”返回 success/single，回答年假余额。
- 停止/重启：`stop_demo.sh` 停止并移除 PID，状态显示未运行；重启后使用重启前 session_id 发送消息返回 HTTP 404（服务重启会话失效，未伪造历史上下文）。
- 端口配置：`API_PORT=8012 UI_PORT=8502` 启动、健康检查、状态和停止均通过，前端自动连接实际 API 端口。
- 失败清理：模拟启动健康检查超时（短超时），脚本返回非零并安全清理本次创建的 PID/进程，无残留端口占用。
- 未运行完整 Dev/Test，未重建数据库/索引，未修改其他用户进程或系统网络配置。
