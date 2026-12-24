#!/usr/bin/env bash
# 查看统一演示服务状态与健康检查（不启动或停止任何服务）。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/demo_common.sh
source "$SCRIPT_DIR/demo_common.sh"
validate_config || exit 1

_status_service() {
  local name="$1" pid_file="$2" owned_fn="$3" host="$4" port="$5" health_url="$6" log_file="$7"
  echo "${name}："
  echo "  地址：${host}:${port}；健康检查：${health_url}"
  echo "  PID 文件：${pid_file}；日志：${log_file}"
  if [ ! -f "$pid_file" ]; then
    if port_in_use "$host" "$port"; then
      echo "  状态：未由本项目启动（端口已被其他进程占用）"
    else
      echo "  状态：未运行"
    fi
    return 0
  fi
  local pid
  if ! pid=$(read_pid_file "$pid_file"); then
    echo "  状态：PID 文件无效"
    return 0
  fi
  if ! pid_alive "$pid"; then
    echo "  状态：未运行（PID 文件过期，PID ${pid}）"
    return 0
  fi
  if ! "$owned_fn" "$pid"; then
    echo "  状态：PID ${pid} 不属于本项目进程，未操作"
    return 0
  fi
  if health_ok "$health_url"; then
    echo "  状态：运行中且健康（PID ${pid}）"
  else
    echo "  状态：运行中但健康检查失败（PID ${pid}）"
  fi
}

_status_service "FastAPI" "$API_PID_FILE" pid_owned_api "$API_HOST" "$API_PORT" "${API_URL}/health" "$API_LOG"
_status_service "Streamlit" "$UI_PID_FILE" pid_owned_ui "$UI_HOST" "$UI_PORT" "${UI_URL}/_stcore/health" "$UI_LOG"
echo "运行目录：${RUNTIME_DIR}"
echo "配置：API=${API_HOST}:${API_PORT}，UI=${UI_HOST}:${UI_PORT}（可用 API_PORT/UI_PORT 等环境变量或 .env 修改）"
