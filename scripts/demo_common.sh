#!/usr/bin/env bash
# Demo 启停脚本公共函数：配置读取、PID/进程归属校验、端口与健康检查。

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

_dotenv_get() {
  local key="$1" file="$ROOT/.env" line value
  [ -f "$file" ] || return 1
  line=$(grep -E "^[[:space:]]*${key}=" "$file" | tail -n 1 || true)
  [ -n "$line" ] || return 1
  value="${line#*=}"
  value="${value%$'\r'}"
  value="${value%\"}"
  value="${value#\"}"
  value="${value%\'}"
  value="${value#\'}"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  [ -n "$value" ] || return 1
  printf '%s' "$value"
}

config_value() {
  local key="$1" default="$2" value
  value=$(printenv "$key" 2>/dev/null || true)
  if [ -n "$value" ]; then
    printf '%s' "$value"
    return 0
  fi
  if value=$(_dotenv_get "$key"); then
    printf '%s' "$value"
    return 0
  fi
  printf '%s' "$default"
}

API_HOST="$(config_value API_HOST 127.0.0.1)"
API_PORT="$(config_value API_PORT 18010)"
UI_HOST="$(config_value UI_HOST 127.0.0.1)"
UI_PORT="$(config_value UI_PORT 18501)"
START_TIMEOUT="$(config_value DEMO_START_TIMEOUT 60)"
STOP_TIMEOUT="$(config_value DEMO_STOP_TIMEOUT 10)"
RUNTIME_DIR="$(config_value DEMO_RUNTIME_DIR "$ROOT/logs/demo")"
case "$RUNTIME_DIR" in
  /*) ;;
  *) RUNTIME_DIR="$ROOT/$RUNTIME_DIR" ;;
esac
API_PID_FILE="$RUNTIME_DIR/api.pid"
UI_PID_FILE="$RUNTIME_DIR/ui.pid"
API_LOG="$RUNTIME_DIR/api.log"
UI_LOG="$RUNTIME_DIR/ui.log"
API_MARKER="$ROOT/scripts/run_api.py"
UI_MARKER="$ROOT/src/enterpriseagent/ui/app.py"
UI_RUNNER_MARKER="$ROOT/scripts/run_ui.py"

_display_host() {
  local host="$1"
  if [ "$host" = "0.0.0.0" ] || [ "$host" = "::" ]; then
    printf '127.0.0.1'
  else
    printf '%s' "$host"
  fi
}

API_DISPLAY_HOST="$(_display_host "$API_HOST")"
UI_DISPLAY_HOST="$(_display_host "$UI_HOST")"
API_URL="http://${API_DISPLAY_HOST}:${API_PORT}"
UI_URL="http://${UI_DISPLAY_HOST}:${UI_PORT}"

validate_config() {
  local host_pattern='^[A-Za-z0-9._:-]+$'
  if ! [[ "$API_HOST" =~ $host_pattern ]]; then
    echo "错误：API_HOST 非法" >&2
    return 1
  fi
  if ! [[ "$UI_HOST" =~ $host_pattern ]]; then
    echo "错误：UI_HOST 非法" >&2
    return 1
  fi
  if ! [[ "$API_PORT" =~ ^[0-9]+$ ]] || [ "$API_PORT" -lt 1 ] || [ "$API_PORT" -gt 65535 ]; then
    echo "错误：API_PORT 非法：$API_PORT" >&2
    return 1
  fi
  if ! [[ "$UI_PORT" =~ ^[0-9]+$ ]] || [ "$UI_PORT" -lt 1 ] || [ "$UI_PORT" -gt 65535 ]; then
    echo "错误：UI_PORT 非法：$UI_PORT" >&2
    return 1
  fi
  if ! [[ "$START_TIMEOUT" =~ ^[0-9]+$ ]] || [ "$START_TIMEOUT" -lt 1 ]; then
    START_TIMEOUT=60
  fi
  if ! [[ "$STOP_TIMEOUT" =~ ^[0-9]+$ ]] || [ "$STOP_TIMEOUT" -lt 1 ]; then
    STOP_TIMEOUT=10
  fi
}

pid_alive() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  local cmd
  cmd="$(pid_cmdline "$pid")"
  [ -n "$cmd" ] || return 1
  return 0
}

pid_cmdline() {
  local pid="$1"
  if [ -r "/proc/$pid/cmdline" ]; then
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true
  else
    ps -p "$pid" -o args= 2>/dev/null || true
  fi
}

pid_matches_markers() {
  local pid="$1"; shift
  local cmd
  cmd="$(pid_cmdline "$pid")"
  [ -n "$cmd" ] || return 1
  local marker
  for marker in "$@"; do
    case "$cmd" in
      *"$marker"*) return 0 ;;
    esac
  done
  return 1
}

pid_owned_api() {
  pid_matches_markers "$1" "$API_MARKER"
}

pid_owned_ui() {
  pid_matches_markers "$1" "$UI_MARKER" "$UI_RUNNER_MARKER"
}

read_pid_file() {
  local file="$1" pid
  [ -f "$file" ] || return 1
  pid=$(tr -d '[:space:]' < "$file" 2>/dev/null || true)
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  printf '%s' "$pid"
}

port_in_use() {
  local host="$1" port="$2"
  host="$(_display_host "$host")"
  timeout 1 bash -c "exec 3<>/dev/tcp/${host}/${port}" >/dev/null 2>&1
}

cmdline_has_port() {
  local pid="$1" flag="$2" port="$3"
  local cmd
  cmd="$(pid_cmdline "$pid")"
  case "$cmd" in
    *"$flag $port"*|*"$flag=$port"*) return 0 ;;
    *) return 1 ;;
  esac
}

wait_for_health() {
  local url="$1" pid="$2" timeout_seconds="${3:-60}"
  local deadline=$((SECONDS + timeout_seconds))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! pid_alive "$pid"; then
      return 1
    fi
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

health_ok() {
  local url="$1"
  curl -fsS --max-time 2 "$url" >/dev/null 2>&1
}

terminate_owned_pid() {
  local pid="$1"
  kill "$pid" 2>/dev/null || return 1
  local steps=$((STOP_TIMEOUT * 5)) i=0
  while [ "$i" -lt "$steps" ]; do
    if ! pid_alive "$pid"; then
      return 0
    fi
    sleep 0.2
    i=$((i + 1))
  done
  kill -9 "$pid" 2>/dev/null || true
  sleep 0.2
  ! pid_alive "$pid"
}


acquire_runtime_lock() {
  mkdir -p "$RUNTIME_DIR" || return 1
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$RUNTIME_DIR/demo.lock" || return 1
    if ! flock -w "$START_TIMEOUT" 9; then
      echo "错误：另一个启停操作正在进行，请稍后重试" >&2
      return 1
    fi
  fi
  return 0
}
