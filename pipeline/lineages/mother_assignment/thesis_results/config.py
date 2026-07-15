"""Configuration dataclasses for the thesis results suite.

Headline condition (Results): ``crop_percentile`` / merged tracks,
``fair_adult_disk_pm1``, ``pseudo_extra_trees_q50`` (deployed) or ``q75``.
Canonical run id: ``experiment_30039765``.

``ModelConfig.class_weight`` applies to logistic/SVM rankers only; ExtraTrees
training uses event-balanced ``sample_weight`` (see ``train_schedules`` and
``StandardExtraTreesRanker``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

import yaml

from mother_assignment.models.candidate_geometry_filter import DEFAULT_DAUGHTER_INFERENCE
from pipeline.paths import expand_path

if TYPE_CHECKING:
    from .model_families import ModelFamilySpec


@dataclass(frozen=True)
class TrackVersionConfig:
    candidates_glob: str
    bud_regions_glob: str = ""
    cell_regions_glob: str = ""
    merge_split_classes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DataConfig:
    crop_detail_roots: Dict[str, str]
    track_versions: Dict[str, TrackVersionConfig]
    movies: List[str]
    frame_interval_min: float = 5.0
    movie_end_frame: Optional[int] = None
    production_experiment_dir: Optional[str] = None
    crop_run_root: Optional[str] = None
    config_dir: str = "configs"
    delta_pattern: str = "delta_1"
    symlink_segmentation: bool = True
    symlink_tap_features: bool = True
    build_candidates_if_missing: bool = False
    auto_build_upstream_if_missing: bool = True
    rebuild_candidates_if_deriv_missing: bool = True


@dataclass(frozen=True)
class ModelConfig:
    model: str = "pairwise_logreg"
    feature_set: str = "thesis_final_13"
    candidate_filter: str = "none"
    daughter_inference: str = DEFAULT_DAUGHTER_INFERENCE
    C: List[float] = field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0])
    seed: int = 7
    max_iter: int = 100000
    class_weight: str = "balanced"
    tune_c: bool = True


@dataclass(frozen=True)
class CombinatorialConfig:
    min_heldout: int = 1
    max_heldout: int = 5


@dataclass(frozen=True)
class InferenceConfig:
    """Headline held-out metrics use LOMO bundles (one movie held out per bundle)."""

    primary_holdout_k: int = 1


@dataclass(frozen=True)
class TrainingConfig:
    regimes: List[str] = field(
        default_factory=lambda: ["full_all_detected", "combinatorial_holdout_all_detected"]
    )
    combinatorial: CombinatorialConfig = field(default_factory=CombinatorialConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    event_universe: str = "all_detected"
    prune_bundles_min_free_gb: float = 20.0


@dataclass(frozen=True)
class FiguresConfig:
    n_representative_cells: int = 15
    event_panel_examples_per_condition: int = 6
    before_during_after_offsets: List[int] = field(default_factory=lambda: [-3, 0, 3])
    dpi: int = 300
    frame_tolerance: int = 1


@dataclass(frozen=True)
class ThesisResultsConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    figures: FiguresConfig
    model_families: List["ModelFamilySpec"]
    name: str = "thesis_results"
    out: Optional[str] = None
    stage_inputs: str = "symlink"

    def resolved_crop_roots(self) -> Dict[str, Path]:
        return {k: expand_path(v) for k, v in self.data.crop_detail_roots.items()}


# Late import avoided in dataclass - ModelFamilySpec set in load_thesis_config


def _expand_track_versions(raw: Mapping[str, Any]) -> Dict[str, TrackVersionConfig]:
    out: Dict[str, TrackVersionConfig] = {}
    for name, spec in raw.items():
        if isinstance(spec, TrackVersionConfig):
            out[name] = spec
        else:
            merge_classes = tuple(spec.get("merge_split_classes") or ())
            out[name] = TrackVersionConfig(
                candidates_glob=str(spec["candidates_glob"]),
                bud_regions_glob=str(spec.get("bud_regions_glob", "")),
                cell_regions_glob=str(spec.get("cell_regions_glob", "")),
                merge_split_classes=merge_classes,
            )
    return out


def load_thesis_config(path: Path) -> ThesisResultsConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    data_raw = raw.get("data", {})
    model_raw = raw.get("model", {})
    training_raw = raw.get("training", {})
    figures_raw = raw.get("figures", {})
    comb_raw = training_raw.get("combinatorial", {})
    infer_raw = training_raw.get("inference", {})

    data = DataConfig(
        crop_detail_roots=dict(data_raw.get("crop_detail_roots", {})),
        track_versions=_expand_track_versions(data_raw.get("track_versions", {})),
        movies=list(data_raw.get("movies", [])),
        frame_interval_min=float(data_raw.get("frame_interval_min", 5.0)),
        movie_end_frame=data_raw.get("movie_end_frame"),
        production_experiment_dir=data_raw.get("production_experiment_dir"),
        crop_run_root=data_raw.get("crop_run_root"),
        config_dir=str(data_raw.get("config_dir", "configs")),
        delta_pattern=str(data_raw.get("delta_pattern", "delta_1")),
        symlink_segmentation=bool(data_raw.get("symlink_segmentation", True)),
        symlink_tap_features=bool(data_raw.get("symlink_tap_features", True)),
        build_candidates_if_missing=bool(data_raw.get("build_candidates_if_missing", False)),
        auto_build_upstream_if_missing=bool(
            data_raw.get("auto_build_upstream_if_missing", True)
        ),
        rebuild_candidates_if_deriv_missing=bool(
            data_raw.get("rebuild_candidates_if_deriv_missing", True)
        ),
    )
    model = ModelConfig(
        model=str(model_raw.get("model", "pairwise_logreg")),
        feature_set=str(model_raw.get("feature_set", "thesis_final_13")),
        candidate_filter=str(model_raw.get("candidate_filter", "none")),
        daughter_inference=str(model_raw.get("daughter_inference", DEFAULT_DAUGHTER_INFERENCE)),
        C=[float(c) for c in model_raw.get("C", [0.001, 0.01, 0.1, 1.0, 10.0])],
        seed=int(model_raw.get("seed", 7)),
        max_iter=int(model_raw.get("max_iter", 100000)),
        class_weight=str(model_raw.get("class_weight", "balanced")),
        tune_c=bool(model_raw.get("tune_c", True)),
    )
    training = TrainingConfig(
        regimes=list(
            training_raw.get(
                "regimes",
                ["full_all_detected", "combinatorial_holdout_all_detected"],
            )
        ),
        combinatorial=CombinatorialConfig(
            min_heldout=int(comb_raw.get("min_heldout", 1)),
            max_heldout=int(comb_raw.get("max_heldout", 5)),
        ),
        inference=InferenceConfig(
            primary_holdout_k=int(infer_raw.get("primary_holdout_k", 1)),
        ),
        event_universe=str(training_raw.get("event_universe", "all_detected")),
        prune_bundles_min_free_gb=float(training_raw.get("prune_bundles_min_free_gb", 20.0)),
    )
    figures = FiguresConfig(
        n_representative_cells=int(figures_raw.get("n_representative_cells", 15)),
        event_panel_examples_per_condition=int(
            figures_raw.get("event_panel_examples_per_condition", 6)
        ),
        before_during_after_offsets=[
            int(x) for x in figures_raw.get("before_during_after_offsets", [-3, 0, 3])
        ],
        dpi=int(figures_raw.get("dpi", 300)),
        frame_tolerance=int(figures_raw.get("frame_tolerance", 1)),
    )
    from .model_families import DEFAULT_MODEL_FAMILIES, DEFAULT_NORMALIZED_FEATURE_SET, model_families_from_config

    models_raw = raw.get("models")
    if models_raw is None:
        models_raw = DEFAULT_MODEL_FAMILIES
    families = model_families_from_config(models_raw=models_raw, legacy_model=model)

    return ThesisResultsConfig(
        name=str(raw.get("name", "thesis_results")),
        out=raw.get("out"),
        data=data,
        model=model,
        training=training,
        figures=figures,
        model_families=families,
        stage_inputs=str(raw.get("stage_inputs", "symlink")),
    )


def _model_families_payload(cfg: ThesisResultsConfig) -> List[Dict[str, Any]]:
    from .model_families import DEFAULT_NORMALIZED_FEATURE_SET

    rows: List[Dict[str, Any]] = []
    for family in cfg.model_families:
        row: Dict[str, Any] = {
            "id": family.id,
            "kind": family.kind,
            "label": family.label,
            "model": family.model,
            "feature_set": family.feature_set,
        }
        if family.threshold:
            row["threshold"] = family.threshold
        if family.normalized_feature_set != DEFAULT_NORMALIZED_FEATURE_SET:
            row["normalized_feature_set"] = family.normalized_feature_set
        if family.pseudo_weight != 0.5:
            row["pseudo_weight"] = family.pseudo_weight
        if family.disagreement_filter:
            row["disagreement_filter"] = family.disagreement_filter
        rows.append(row)
    return rows


def write_resolved_config(cfg: ThesisResultsConfig, path: Path) -> None:
    payload = {
        "name": cfg.name,
        "data": {
            "crop_detail_roots": {k: str(v) for k, v in cfg.resolved_crop_roots().items()},
            "track_versions": {
                k: {
                    "candidates_glob": v.candidates_glob,
                    "bud_regions_glob": v.bud_regions_glob,
                    "cell_regions_glob": v.cell_regions_glob,
                    "merge_split_classes": list(v.merge_split_classes),
                }
                for k, v in cfg.data.track_versions.items()
            },
            "movies": cfg.data.movies,
            "frame_interval_min": cfg.data.frame_interval_min,
            "movie_end_frame": cfg.data.movie_end_frame,
            "production_experiment_dir": cfg.data.production_experiment_dir,
            "crop_run_root": cfg.data.crop_run_root,
            "config_dir": cfg.data.config_dir,
            "delta_pattern": cfg.data.delta_pattern,
            "symlink_segmentation": cfg.data.symlink_segmentation,
            "symlink_tap_features": cfg.data.symlink_tap_features,
            "build_candidates_if_missing": cfg.data.build_candidates_if_missing,
            "auto_build_upstream_if_missing": cfg.data.auto_build_upstream_if_missing,
            "rebuild_candidates_if_deriv_missing": cfg.data.rebuild_candidates_if_deriv_missing,
        },
        "models": _model_families_payload(cfg),
        "model": {
            "model": cfg.model.model,
            "feature_set": cfg.model.feature_set,
            "candidate_filter": cfg.model.candidate_filter,
            "daughter_inference": cfg.model.daughter_inference,
            "C": cfg.model.C,
            "seed": cfg.model.seed,
            "max_iter": cfg.model.max_iter,
            "class_weight": cfg.model.class_weight,
            "tune_c": cfg.model.tune_c,
        },
        "training": {
            "regimes": cfg.training.regimes,
            "combinatorial": {
                "min_heldout": cfg.training.combinatorial.min_heldout,
                "max_heldout": cfg.training.combinatorial.max_heldout,
            },
            "inference": {
                "primary_holdout_k": cfg.training.inference.primary_holdout_k,
            },
            "event_universe": cfg.training.event_universe,
            "prune_bundles_min_free_gb": cfg.training.prune_bundles_min_free_gb,
        },
        "figures": {
            "n_representative_cells": cfg.figures.n_representative_cells,
            "event_panel_examples_per_condition": cfg.figures.event_panel_examples_per_condition,
            "before_during_after_offsets": cfg.figures.before_during_after_offsets,
            "dpi": cfg.figures.dpi,
            "frame_tolerance": cfg.figures.frame_tolerance,
        },
        "stage_inputs": cfg.stage_inputs,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
