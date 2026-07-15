"""Experiment provenance and reproduction helpers."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .config import ThesisResultsConfig, write_resolved_config


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=Path(__file__).resolve().parents[4],
        ).strip()
        return out or None
    except Exception:
        return None


def capture_environment() -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "USER": os.environ.get("USER"),
        "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
        "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


def snapshot_movie_pipeline_configs(
    inputs_dir: Path,
    movie_paths: Mapping[str, Any] | None = None,
) -> None:
    if not movie_paths:
        return
    cfg_dir = inputs_dir / "pipeline_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for movie, paths in movie_paths.items():
        if not isinstance(paths, dict):
            continue
        src = paths.get("config")
        if not src:
            continue
        src_path = Path(str(src))
        if not src_path.is_file():
            continue
        dst = cfg_dir / src_path.name
        if not dst.exists():
            shutil.copy2(src_path, dst)
        copied[movie] = str(dst.resolve())
    if copied:
        (inputs_dir / "pipeline_configs.json").write_text(
            json.dumps(copied, indent=2),
            encoding="utf-8",
        )


def _snapshot_config_sources(
    *,
    experiment_root: Path,
    suite_config_source: Path,
    movie_paths: Mapping[str, Any] | None = None,
) -> None:
    inputs_dir = experiment_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    source = Path(suite_config_source).resolve()
    if source.is_file():
        shutil.copy2(source, inputs_dir / "config_source.yaml")
    snapshot_movie_pipeline_configs(inputs_dir, movie_paths)


def write_experiment_provenance(
    *,
    experiment_root: Path,
    cfg: ThesisResultsConfig,
    inputs_manifest: Mapping[str, Any],
    suite_config_source: Path,
    movie_paths: Mapping[str, Any] | None = None,
) -> None:
    experiment_root = Path(experiment_root)
    inputs_dir = experiment_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    write_resolved_config(cfg, inputs_dir / "config_resolved.yaml")
    _snapshot_config_sources(
        experiment_root=experiment_root,
        suite_config_source=suite_config_source,
        movie_paths=movie_paths,
    )
    (inputs_dir / "inputs.json").write_text(
        json.dumps(inputs_manifest, indent=2, default=str),
        encoding="utf-8",
    )
    commit = git_commit()
    if commit:
        (experiment_root / "git_revision.txt").write_text(commit + "\n", encoding="utf-8")
    (experiment_root / "environment.json").write_text(
        json.dumps(capture_environment(), indent=2),
        encoding="utf-8",
    )
    slurm_env = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("SLURM_", "OUT_ROOT", "LOMO_", "CROP_", "SUITE_", "SMOKE_"))
    }
    (experiment_root / "slurm_submit.env").write_text(
        "\n".join(f"{k}={v}" for k, v in sorted(slurm_env.items())) + "\n",
        encoding="utf-8",
    )
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suite_config_source": str(suite_config_source.resolve()),
        "git_commit": commit,
    }
    (experiment_root / "experiment_metadata.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )


def write_reproduce_script(experiment_root: Path) -> Path:
    experiment_root = Path(experiment_root)
    script = experiment_root / "reproduce.sh"
    repo = Path(__file__).resolve().parents[4]
    content = f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export BUDDING_DETECTION_ROOT="{repo}"
export PYTHONPATH="${{BUDDING_DETECTION_ROOT}}:${{BUDDING_DETECTION_ROOT}}/pipeline/lineages:${{PYTHONPATH:-}}"
python -m mother_assignment.thesis_results.cli \\
  --config inputs/config_resolved.yaml \\
  --out suite \\
  --experiment-root . \\
  "$@"
"""
    script.write_text(content, encoding="utf-8")
    script.chmod(0o755)
    return script


def write_top_level_report(
    experiment_root: Path,
    *,
    summary_lines: list[str],
) -> None:
    lines = [
        "# Thesis results experiment",
        "",
        f"Experiment root: `{experiment_root.resolve()}`",
        "",
        "## Summary",
        "",
        *summary_lines,
        "",
        "## Reproduce",
        "",
        "```bash",
        "./reproduce.sh --reuse",
        "```",
        "",
        "Full re-run: `./reproduce.sh --overwrite`",
        "",
    ]
    (experiment_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
