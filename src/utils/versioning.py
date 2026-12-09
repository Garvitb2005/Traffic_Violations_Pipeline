"""Lightweight dataset, model, and experiment version tracking."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import PROJECT_ROOT


def get_git_revision(repo_dir: Path = PROJECT_ROOT) -> dict[str, str]:
    """Return current Git branch, short commit hash, and dirty status."""
    def _run_git(args: list[str]) -> str:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()
        except Exception:
            return "unknown"

    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    commit = _run_git(["rev-parse", "--short", "HEAD"])
    status = _run_git(["status", "--porcelain"])
    return {
        "branch": branch,
        "commit": commit,
        "dirty": str(bool(status)),
    }


def create_manifest(
    output_path: str | Path,
    *,
    experiment_id: str,
    dataset_version: str,
    dataset_source: str,
    sampling_interval_sec: float | None = None,
    annotation_version: str = "v1.0.0",
    split_seed: int = 42,
    split_strategy: str | None = None,
    model_architecture: str | None = None,
    training_config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON version manifest tracking dataset, code, and experiment metadata."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": get_git_revision(),
        "dataset": {
            "version": dataset_version,
            "source": dataset_source,
            "sampling_interval_sec": sampling_interval_sec,
            "annotation_version": annotation_version,
        },
        "splitting": {
            "seed": split_seed,
            "strategy": split_strategy,
        },
        "model": {
            "architecture": model_architecture,
            "training_config": training_config or {},
        },
        "metrics": metrics or {},
        "extra": extra or {},
    }

    with target.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return target
