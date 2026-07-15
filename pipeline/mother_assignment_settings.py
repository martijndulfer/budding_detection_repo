"""Bridge ``mother_assignment`` YAML settings into production lineage config."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .config import LineageConfig
from .paths import expand_path


@dataclass
class MotherAssignmentConfig:
    """Production mother-assignment settings (``mother_assignment`` YAML section)."""

    crop_detail_approach: str | None = None
    training_scheme: str = "lomo"
    training_regime: str = "pseudo"  # pseudo | supervised | lomo
    models: str = "all"
    inference_model: str = "pseudo_extra_trees_q50_ee6"
    train_model: str | None = None
    feature_set: str = "ee_teacher_curated6"
    normalized_feature_set: str = "ee_teacher_curated6_normalized"
    candidate_filter: str = "fair_adult_disk_pm1"
    production_experiment_dir: str | None = None
    tap_crop_run_root: str | None = None
    tap_train_movie: str | None = None
    bundle_root: str | None = None
    C_values: list[float] = field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0])
    tune_c: bool = True
    max_iter: int = 100_000
    class_weight: str = "balanced"
    event_universe: str = "all_detected"

    @property
    def effective_train_model(self) -> str:
        return str(self.train_model or self.inference_model)

    def resolved_experiment_dir(self, *, tarrow_experiment_dir: str | None) -> Path:
        raw = self.production_experiment_dir or tarrow_experiment_dir
        if not raw:
            raise ValueError(
                "production experiment dir missing "
                "(set tarrow.experiment_dir or mother_assignment.production_experiment_dir)"
            )
        return Path(expand_path(raw))


def mother_assignment_from_dict(raw: dict[str, Any] | None) -> MotherAssignmentConfig:
    section = raw if isinstance(raw, dict) else {}
    keys = {f.name for f in fields(MotherAssignmentConfig)}
    return MotherAssignmentConfig(**{k: v for k, v in section.items() if k in keys})


def apply_mother_assignment_to_lineage(
    lineage: LineageConfig,
    ma: MotherAssignmentConfig,
    *,
    experiment_dir: str | Path | None,
) -> LineageConfig:
    """Copy inference model + feature policy from ``mother_assignment`` into ``lineage``."""
    model_id = str(ma.inference_model).strip()
    feature_set = str(ma.normalized_feature_set or ma.feature_set).strip()
    bundles_root = ma.bundle_root or ma.production_experiment_dir or experiment_dir
    bundles_root = expand_path(bundles_root) if bundles_root else None

    updates: dict[str, Any] = {
        "mother_model_type": model_id,
        "feature_set": feature_set,
        "candidate_filter": str(ma.candidate_filter),
    }
    if bundles_root is not None:
        updates["pretrained_bundles_dir"] = str(bundles_root)
    return replace(lineage, **updates)


def publish_bundle_to_experiment(
    bundle_dir: Path,
    experiment_dir: Path,
    model_id: str,
) -> Path:
    """Install ``model_bundle.joblib`` at ``{experiment_dir}/{model_id}/``."""
    bundle_dir = Path(bundle_dir)
    src = bundle_dir / "model_bundle.joblib"
    if not src.is_file() and bundle_dir.name == "bundles":
        src = bundle_dir / "model_bundle.joblib"
    if not src.is_file():
        raise FileNotFoundError(f"Missing trained bundle: {src}")

    dest_dir = Path(experiment_dir) / model_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_bundle = dest_dir / "model_bundle.joblib"
    shutil.copy2(src, dest_bundle)

    meta_src = bundle_dir / "model_metadata.json"
    if meta_src.is_file():
        shutil.copy2(meta_src, dest_dir / "model_metadata.json")
    return dest_bundle
