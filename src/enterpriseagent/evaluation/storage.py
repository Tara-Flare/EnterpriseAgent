"""评估运行目录、JSONL 持久化、清单和断点续跑。"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseagent.evaluation.schemas import (
    EvaluationRunRecord,
    RunSummary,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_metadata(project_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "worktree_clean": not bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "worktree_clean": None}


def config_fingerprint(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RunStorage:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.manifest_path = self.run_dir / "run_manifest.json"
        self.results_path = self.run_dir / "results.jsonl"
        self.errors_path = self.run_dir / "errors.jsonl"
        self.summary_path = self.run_dir / "run_summary.json"

    def initialize(
        self,
        manifest: dict[str, Any],
        *,
        resume: bool = False,
    ) -> None:
        if resume:
            if not self.manifest_path.exists():
                raise ValueError(f"无法续跑：缺少 {self.manifest_path}")
            previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if previous.get("config_hash") != manifest.get("config_hash"):
                raise ValueError("无法续跑：原实验配置与当前配置不一致")
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if self.results_path.exists():
            self.results_path.unlink()
        if self.errors_path.exists():
            self.errors_path.unlink()
        self.results_path.touch()

    def append_result(self, record: EvaluationRunRecord) -> None:
        with self.results_path.open("a", encoding="utf-8") as file:
            file.write(record.model_dump_json() + "\n")
            file.flush()

    def append_error(self, record: EvaluationRunRecord) -> None:
        payload = {
            "run_id": record.run_id,
            "system_name": record.system_name.value,
            "sample_id": record.sample_id,
            "execution_status": record.execution_status.value,
            "error": record.error,
        }
        with self.errors_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")
            file.flush()

    def completed_keys(self) -> set[str]:
        if not self.results_path.exists():
            return set()
        keys: set[str] = set()
        for line in self.results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            system = payload.get("system_name")
            sample_id = payload.get("sample_id")
            if isinstance(system, str) and isinstance(sample_id, str):
                keys.add(f"{system}:{sample_id}")
        return keys

    def load_result_payloads(self) -> list[dict[str, Any]]:
        if not self.results_path.exists():
            return []
        payloads: list[dict[str, Any]] = []
        for line in self.results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                payloads.append(payload)
        return payloads

    def write_summary(self, summary: RunSummary) -> None:
        self.summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def finish_manifest(self, *, status: str) -> None:
        if not self.manifest_path.exists():
            return
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["completed_at"] = datetime.now(UTC).replace(microsecond=0).isoformat()
        manifest["status"] = status
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def build_manifest(
    *,
    run_id: str,
    config: dict[str, Any],
    plan: list[dict[str, Any]],
    project_root: Path,
    settings,
    strategy: str,
    top_k: int,
    no_reranker: bool,
    gold_manifest_sha256: str,
    gold_dataset_sha256: str,
    gold_manifest: dict[str, Any],
) -> dict[str, Any]:
    git = git_metadata(project_root)
    models = {
        "llm": settings.llm_model,
        "embedding": settings.embedding_model,
        "reranker": settings.rerank_model if not no_reranker else None,
    }
    retrieval = {
        "strategy": strategy,
        "top_k": top_k,
        "no_reranker": no_reranker,
        "qdrant_url": settings.qdrant_url,
        "markdown_collection": "enterprise_chunks_markdown_v1",
        "fixed_collection": "enterprise_chunks_fixed_v1",
        "chunk_file_sha256": {
            "fixed": (
                sha256_file(project_root / "data" / "processed" / "chunks_fixed.jsonl")
                if (project_root / "data" / "processed" / "chunks_fixed.jsonl").exists()
                else None
            ),
            "markdown": (
                sha256_file(
                    project_root / "data" / "processed" / "chunks_markdown.jsonl"
                )
                if (project_root / "data" / "processed" / "chunks_markdown.jsonl").exists()
                else None
            ),
        },
    }
    agent_budget = {
        "max_decisions": 5,
        "max_tool_calls": 8,
        "max_retrievals": 3,
    }
    fingerprint_payload = {
        "config": config,
        "git_commit": git["commit"],
        "models": models,
        "retrieval": retrieval,
        "agent_budget": agent_budget,
        "gold_manifest_sha256": gold_manifest_sha256,
        "gold_dataset_sha256": gold_dataset_sha256,
    }
    return {
        "run_id": run_id,
        "started_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "status": "running",
        "git": git,
        "gold": {
            "version": gold_manifest.get("evaluation_version"),
            "manifest_sha256": gold_manifest_sha256,
            "dataset_sha256": gold_dataset_sha256,
        },
        "config": config,
        "config_hash": config_fingerprint(fingerprint_payload),
        "plan": plan,
        "models": models,
        "retrieval": retrieval,
        "agent_budget": agent_budget,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
