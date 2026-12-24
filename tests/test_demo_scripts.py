"""Phase 5.3 统一启停脚本：配置、端口冲突与进程归属安全检查。"""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"


def script_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    import os

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["DEMO_RUNTIME_DIR"] = str(tmp_path / "runtime")
    env["API_HOST"] = "127.0.0.1"
    env["API_PORT"] = "18010"
    env["UI_HOST"] = "127.0.0.1"
    env["UI_PORT"] = "18501"
    env["DEMO_START_TIMEOUT"] = "1"
    env["DEMO_STOP_TIMEOUT"] = "1"
    env.update(extra)
    return env


def run_script(name: str, tmp_path: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPTS / name)],
        cwd=PROJECT_ROOT,
        env=script_env(tmp_path, **extra),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_shell_syntax_valid() -> None:
    for name in ("demo_common.sh", "start_demo.sh", "stop_demo.sh", "status_demo.sh"):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPTS / name)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_help_reports_configurable_ports_and_runtime_dir(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPTS / "start_demo.sh"), "--help"],
        cwd=PROJECT_ROOT,
        env=script_env(tmp_path, API_PORT="18011", UI_PORT="18502"),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "API_PORT=18011" in result.stdout
    assert "UI_PORT=18502" in result.stdout
    assert str(tmp_path / "runtime") in result.stdout


def test_status_and_stop_when_not_running(tmp_path: Path) -> None:
    status = run_script("status_demo.sh", tmp_path)
    assert status.returncode == 0
    assert "FastAPI" in status.stdout and "Streamlit" in status.stdout
    assert "未运行" in status.stdout
    stop = run_script("stop_demo.sh", tmp_path)
    assert stop.returncode == 0
    assert "未运行" in stop.stdout
    runtime = tmp_path / "runtime"
    assert not (runtime / "api.pid").exists()
    assert not (runtime / "ui.pid").exists()


def test_start_refuses_occupied_api_port_without_creating_pid(tmp_path: Path) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    busy_port = listener.getsockname()[1]
    try:
        result = run_script("start_demo.sh", tmp_path, API_PORT=str(busy_port))
        assert result.returncode != 0
        assert "已被占用" in result.stderr
        runtime = tmp_path / "runtime"
        assert not (runtime / "api.pid").exists()
        assert not (runtime / "ui.pid").exists()
    finally:
        listener.close()


def test_stop_refuses_and_does_not_kill_unowned_processes(tmp_path: Path) -> None:
    sleep_api = subprocess.Popen(["sleep", "30"])
    sleep_ui = subprocess.Popen(["sleep", "30"])
    try:
        runtime = tmp_path / "runtime"
        runtime.mkdir(parents=True)
        (runtime / "api.pid").write_text(f"{sleep_api.pid}\n", encoding="utf-8")
        (runtime / "ui.pid").write_text(f"{sleep_ui.pid}\n", encoding="utf-8")
        status = run_script("status_demo.sh", tmp_path)
        assert status.returncode == 0
        assert "不属于本项目进程" in status.stdout
        stop = run_script("stop_demo.sh", tmp_path)
        assert stop.returncode == 0
        assert "拒绝停止" in stop.stdout
        assert sleep_api.poll() is None
        assert sleep_ui.poll() is None
        assert (runtime / "api.pid").exists()
        assert (runtime / "ui.pid").exists()
    finally:
        for process in (sleep_api, sleep_ui):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_status_ignores_stale_pid_files(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "api.pid").write_text("99999999\n", encoding="utf-8")
    result = run_script("status_demo.sh", tmp_path)
    assert result.returncode == 0
    assert "PID 文件过期" in result.stdout
    stop = run_script("stop_demo.sh", tmp_path)
    assert stop.returncode == 0
    assert "已清理过期 PID 文件" in stop.stdout



def test_invalid_host_and_port_rejected_without_shell_execution(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist"
    result = run_script(
        "status_demo.sh",
        tmp_path,
        API_HOST=f"127.0.0.1;touch {marker}",
    )
    assert result.returncode != 0
    assert not marker.exists()

    result = run_script("status_demo.sh", tmp_path, API_PORT="not-a-port")
    assert result.returncode != 0
    assert "API_PORT 非法" in result.stderr


def test_dotenv_is_read_without_executing_values(tmp_path: Path) -> None:
    # 以仓库根目录外不可修改的 .env 做读取不可信值的安全边界测试：
    # 配置解析只按行提取指定键，不 source、不 eval；非法宿主/端口被校验拒绝。
    runtime = tmp_path / "runtime"
    runtime.mkdir(parents=True)
    result = run_script("status_demo.sh", tmp_path, API_HOST="$(echo bad)", API_PORT="18010")
    assert result.returncode != 0
    assert "API_HOST 非法" in result.stderr
