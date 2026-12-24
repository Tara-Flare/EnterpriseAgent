#!/usr/bin/env bash
# 统一启动 FastAPI（默认 127.0.0.1:18010）与 Streamlit（默认 127.0.0.1:18501）。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/demo_common.sh
source "$SCRIPT_DIR/demo_common.sh"
validate_config || exit 1

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  cat <<EOF
用法：scripts/start_demo.sh
环境变量/ .env 配置：API_HOST=${API_HOST} API_PORT=${API_PORT} UI_HOST=${UI_HOST} UI_PORT=${UI_PORT}
运行目录：${RUNTIME_DIR}（日志与 PID 文件，不提交 Git）
EOF
  exit 0
fi

cd "$ROOT" || exit 1
acquire_runtime_lock || exit 1

CREATED_API_PID=""
CREATED_UI_PID=""
START_OK=0

_cleanup_created() {
  if [ -n "$CREATED_UI_PID" ] && pid_alive "$CREATED_UI_PID" && pid_owned_ui "$CREATED_UI_PID"; then
    terminate_owned_pid "$CREATED_UI_PID" || true
  fi
  if [ -n "$CREATED_UI_PID" ]; then
    local existing
    existing=$(read_pid_file "$UI_PID_FILE" 2>/dev/null || true)
    [ "$existing" = "$CREATED_UI_PID" ] && rm -f "$UI_PID_FILE"
  fi
  if [ -n "$CREATED_API_PID" ] && pid_alive "$CREATED_API_PID" && pid_owned_api "$CREATED_API_PID"; then
    terminate_owned_pid "$CREATED_API_PID" || true
  fi
  if [ -n "$CREATED_API_PID" ]; then
    local existing
    existing=$(read_pid_file "$API_PID_FILE" 2>/dev/null || true)
    [ "$existing" = "$CREATED_API_PID" ] && rm -f "$API_PID_FILE"
  fi
}

on_exit() {
  local rc=$?
  if [ "$START_OK" -ne 1 ]; then
    _cleanup_created
  fi
  exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT TERM

_inspect_service() {
  local name="$1" pid_file="$2" owned_fn="$3" port_flag="$4" port="$5" host="$6"
  if [ -f "$pid_file" ]; then
    local pid
    if pid=$(read_pid_file "$pid_file") && pid_alive "$pid"; then
      if ! "$owned_fn" "$pid"; then
        echo "错误：$name PID 文件指向非本项目进程（PID $pid），拒绝覆盖" >&2
        return 1
      fi
      if ! cmdline_has_port "$pid" "$port_flag" "$port"; then
        echo "错误：$name 已有本项目进程（PID $pid）但端口与配置不同，请先执行 scripts/stop_demo.sh" >&2
        return 1
      fi
      echo "existing"
      return 0
    fi
    rm -f "$pid_file"
  fi
  if port_in_use "$host" "$port"; then
    echo "错误：$name 端口 ${host}:${port} 已被占用，拒绝启动" >&2
    return 1
  fi
  echo "start"
}

API_STATE="$(_inspect_service "FastAPI" "$API_PID_FILE" pid_owned_api --port "$API_PORT" "$API_HOST")" || exit 1
UI_STATE="$(_inspect_service "Streamlit" "$UI_PID_FILE" pid_owned_ui --server.port "$UI_PORT" "$UI_HOST")" || exit 1

PYTHON_BIN=""
if [ "$API_STATE" = "start" ] || [ "$UI_STATE" = "start" ]; then
  PYTHON_BIN="$(cd "$ROOT" && env -u PYTHONPATH uv run --locked python -c 'import sys; print(sys.executable)' 2>/dev/null || true)"
  if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo "错误：无法解析 uv 锁定环境中的 Python，请先执行 uv sync --locked" >&2
    exit 1
  fi
  mkdir -p "$RUNTIME_DIR"
fi

if [ "$API_STATE" = "start" ]; then
  echo "启动 FastAPI：${API_HOST}:${API_PORT}（日志：${API_LOG}）"
  nohup "$PYTHON_BIN" "$ROOT/scripts/run_api.py" --host "$API_HOST" --port "$API_PORT" --log-level info >>"$API_LOG" 2>&1 </dev/null 9>&- &
  CREATED_API_PID=$!
  echo "$CREATED_API_PID" > "$API_PID_FILE"
  if ! wait_for_health "${API_URL}/health" "$CREATED_API_PID" "$START_TIMEOUT"; then
    echo "错误：FastAPI 健康检查失败，已清理本次启动的进程；请查看日志 ${API_LOG}" >&2
    exit 1
  fi
  echo "FastAPI 已启动（PID ${CREATED_API_PID}，${API_URL}）"
else
  echo "FastAPI 已在运行（端口 ${API_PORT}）"
fi

if [ "$UI_STATE" = "start" ]; then
  echo "启动 Streamlit：${UI_HOST}:${UI_PORT} -> API ${API_URL}（日志：${UI_LOG}）"
  API_BASE_URL="$API_URL" nohup "$PYTHON_BIN" -m streamlit run "$ROOT/src/enterpriseagent/ui/app.py" \
    --server.address "$UI_HOST" \
    --server.port "$UI_PORT" \
    --server.headless true \
    --browser.gatherUsageStats false >>"$UI_LOG" 2>&1 </dev/null 9>&- &
  CREATED_UI_PID=$!
  echo "$CREATED_UI_PID" > "$UI_PID_FILE"
  if ! wait_for_health "${UI_URL}/_stcore/health" "$CREATED_UI_PID" "$START_TIMEOUT"; then
    echo "错误：Streamlit 健康检查失败，已清理本次启动的进程；请查看日志 ${UI_LOG}" >&2
    exit 1
  fi
  echo "Streamlit 已启动（PID ${CREATED_UI_PID}，${UI_URL}）"
else
  echo "Streamlit 已在运行（端口 ${UI_PORT}）"
fi

START_OK=1
echo "演示环境已就绪："
echo "  FastAPI  : ${API_URL}  （文档 ${API_URL}/docs）"
echo "  Streamlit: ${UI_URL}"
echo "  日志目录 : ${RUNTIME_DIR}"
echo "  常用命令 : scripts/status_demo.sh / scripts/stop_demo.sh"
