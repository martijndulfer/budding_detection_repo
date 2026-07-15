"""Configuration loading for lineage mother-assignment validation experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml


@dataclass(frozen=True)
class ValidationConfig:
    """Typed container for experiment matrix inputs and evaluation defaults."""

    name: str
    base_config: Path
    candidates_v3: Path
    output_root: Path
    feature_sets: List[str]
    models: List[str]
    candidate_filters: List[str]
    train_movies: List[str]
    test_movies: List[str]
    all_movies: List[str]
    final_model: str = "pairwise_logreg"
    final_feature_set: str = "thesis_final_13"
    final_candidate_filter: str = "none"
    n_bootstrap: int = 10000
    random_seed: int = 7
    max_heldout: int = 5
    temporal_sweeps: Dict[str, List[Any]] = field(default_factory=dict)
    minimal_training_sets: Dict[str, List[str]] = field(default_factory=dict)
    end_to_end_splits: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    input_degradations: List[str] = field(default_factory=lambda: [
        "none",
        "feature_dropout_10",
        "feature_dropout_25",
        "feature_dropout_40",
        "feature_noise_05",
        "feature_noise_10",
        "feature_noise_25",
        "drop_motion",
        "drop_image_neck",
        "drop_deformation",
    ])


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file and return its mapping payload."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_validation_config(path: Path) -> ValidationConfig:
    """Parse YAML experiment config into a validated ``ValidationConfig`` dataclass."""
    raw = load_yaml(path)
    required = ["name", "base_config", "candidates_v3", "output_root", "all_movies"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Validation config missing keys: {missing}")

    return ValidationConfig(
        name=str(raw["name"]),
        base_config=Path(raw["base_config"]),
        candidates_v3=Path(raw["candidates_v3"]),
        output_root=Path(raw["output_root"]),
        feature_sets=list(raw.get("feature_sets", ["thesis_final_13", "stable_features_v3"])),
        models=list(raw.get("models", ["logreg_classifier", "pairwise_logreg", "linear_svm"])),
        candidate_filters=list(raw.get("candidate_filters", ["none"])),
        train_movies=list(raw.get("train_movies", [])),
        test_movies=list(raw.get("test_movies", [])),
        all_movies=list(raw["all_movies"]),
        final_model=str(raw.get("final_model", "pairwise_logreg")),
        final_feature_set=str(raw.get("final_feature_set", "thesis_final_13")),
        final_candidate_filter=str(raw.get("final_candidate_filter", "none")),
        n_bootstrap=int(raw.get("n_bootstrap", 10000)),
        random_seed=int(raw.get("random_seed", 7)),
        max_heldout=int(raw.get("max_heldout", 5)),
        temporal_sweeps=dict(raw.get("temporal_sweeps", {})),
        minimal_training_sets=dict(raw.get("minimal_training_sets", {})),
        end_to_end_splits=dict(raw.get("end_to_end_splits", {})),
        input_degradations=list(raw.get("input_degradations", [
            "none",
            "feature_dropout_10",
            "feature_dropout_25",
            "feature_dropout_40",
            "feature_noise_05",
            "feature_noise_10",
            "feature_noise_25",
            "drop_motion",
            "drop_image_neck",
            "drop_deformation",
        ])),

    )
