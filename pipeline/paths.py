"""Shared path helpers for pipeline entrypoints."""

from __future__ import annotations

import getpass
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_USER_PLACEHOLDER_RE = re.compile(r"\$USER\b|\$\{USER\}")


def _resolve_user_placeholder(path_str: str) -> str:
    """Replace ``$USER`` / ``${USER}`` when ``expandvars`` did not substitute them."""
    if not _USER_PLACEHOLDER_RE.search(path_str):
        return path_str
    user = (
        os.environ.get("USER")
        or os.environ.get("LOGNAME")
        or os.environ.get("USERNAME")
        or getpass.getuser()
    )
    if not user:
        return path_str
    return _USER_PLACEHOLDER_RE.sub(user, path_str)


def expand_path(p: str | Path | None) -> Path | None:
    """Expand environment variables, ``~``, and ``$USER`` placeholders in a path."""
    if p is None:
        return None
    expanded = os.path.expanduser(os.path.expandvars(str(p)))
    expanded = _resolve_user_placeholder(expanded)
    return Path(expanded).resolve()


def infer_experiment_dir_from_lineages_output(output_dir: str | Path) -> Path:
    """Map ``eval_<movie>/lineages`` to the parent experiment directory."""
    lineages_dir = Path(output_dir).resolve()
    return lineages_dir.parent.parent


def _mother_ranker_bundle_subdirs(model_name: str) -> list[str]:
    """Standard bundle folder names under an experiment root."""
    base = str(model_name).strip()
    if not base:
        return []
    names = [base]
    if not base.endswith("_lomo"):
        names.append(f"{base}_lomo")
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def resolve_mother_ranker_bundle_path(
    *,
    model_name: str,
    output_dir: str | Path,
    explicit_path: str | Path | None = None,
    pretrained_bundles_dir: str | Path | None = None,
    pipeline_mode: str = "inference",
) -> Path:
    """
    Resolve ``model_bundle.joblib`` for SVM/logreg/pairwise mother rankers.

    When ``explicit_path`` is unset and ``mode`` is ``inference``, search under
    the experiment root (``pretrained_bundles_dir`` or parent of ``eval_*``):

    - ``{root}/{model_name}/model_bundle.joblib``
    - ``{root}/{model_name}_lomo/model_bundle.joblib`` (when applicable)

    Then fall back to ``<eval_dir>/lineages/model_bundle.joblib``. Training mode
    always targets the per-movie lineages directory.
    """
    out_dir = Path(output_dir).resolve()
    if explicit_path:
        resolved = expand_path(explicit_path)
        if resolved is None:
            raise ValueError("model_bundle_path resolved to empty path")
        return resolved

    bundles_root = (
        expand_path(pretrained_bundles_dir)
        if pretrained_bundles_dir
        else infer_experiment_dir_from_lineages_output(out_dir)
    )
    mode = str(pipeline_mode).strip().lower()

    if mode != "train":
        for subdir in _mother_ranker_bundle_subdirs(model_name):
            candidate = bundles_root / subdir / "model_bundle.joblib"
            if candidate.is_file():
                logger.info(
                    "Using pretrained mother-ranker bundle: %s (model=%s)",
                    candidate,
                    model_name,
                )
                return candidate
        local_bundle = out_dir / "model_bundle.joblib"
        if local_bundle.is_file():
            logger.info("Using per-movie mother-ranker bundle: %s", local_bundle)
            return local_bundle
        return bundles_root / model_name / "model_bundle.joblib"

    return out_dir / "model_bundle.joblib"


def generate_output_dir(base_dir: str | Path, experiment_name: str | None = None) -> Path:
    """
    Generate experiment output directory with automatic versioning.

    SLURM: ``{base_dir}/{job_name}_{job_id}``
    Local: ``{base_dir}/version_v{N}`` (auto-incremented)
    """
    base_dir = Path(base_dir)

    if experiment_name:
        experiment_dir = base_dir / experiment_name
        logger.info("Using explicit experiment name: %s", experiment_name)
        logger.info("Experiment directory: %s", experiment_dir)
        return experiment_dir

    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    slurm_job_name = os.environ.get("SLURM_JOB_NAME")

    if slurm_job_id and slurm_job_name:
        experiment_dir = base_dir / f"{slurm_job_name}_{slurm_job_id}"
        logger.info("SLURM job detected: %s (ID: %s)", slurm_job_name, slurm_job_id)
        logger.info("Experiment directory: %s", experiment_dir)
        return experiment_dir

    version_num = 1
    while True:
        experiment_dir = base_dir / f"version_v{version_num}"
        if not experiment_dir.exists():
            logger.info("Local run: Creating new version directory v%d", version_num)
            logger.info("Experiment directory: %s", experiment_dir)
            return experiment_dir
        version_num += 1
