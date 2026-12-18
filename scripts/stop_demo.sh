#!/usr/bin/env bash
# 停止由 start_demo.sh 启动且确认归属本项目的服务；不停止其他进程。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/demo_common.sh
source "$SCRIPT_DIR/demo_common.sh"
validate_config || exit 1
acquire_runtime_lock || exit 1

_stop_service() {
  local name="$1" pid_file="$2" owned_fn="$3"
  if [ ! -f "$pid_file" ]; then
    echo "${name}：未运行"
    return 0
  fi
  local pid
  if ! pid=$(read_pid_file "$pid_file"); then
    echo "${name}：PID 文件无效，跳过（${pid_file}）"
    return 0
  fi
  if ! pid_alive "$pid"; then
    rm -f "$pid_file"
    echo "${name}：未运行（已清理过期 PID 文件）"
    return 0
  fi
  if ! "$owned_fn" "$pid"; then
    echo "${name}：拒绝停止 PID ${pid}，进程不属于本项目"
    return 0
  fi
  echo "停止 ${name}（PID ${pid}）..."
  if terminate_owned_pid "$pid"; then
    rm -f "$pid_file"
    echo "${name}：已停止"
  else
    echo "${name}：停止超时，PID ${pid} 仍存活" >&2
    return 1
  fi
}

status=0
_stop_service "Streamlit" "$UI_PID_FILE" pid_owned_ui || status=1
_stop_service "FastAPI" "$API_PID_FILE" pid_owned_api || status=1
exit "$status"
