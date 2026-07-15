"""Research inference model registry and scoring (no manual labels in training path)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from pipeline.experiments.crop_detail_threshold.run_bundle_inference import load_bundle_ranker
from pipeline.experiments.crop_detail_threshold.research_inference.metrics import add_event_margins_label_free
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    THRESHOLD_QUANTILES,
    _apply_pseudo_labels,
    _fold_margin_threshold,
    _pseudo_selection,
    _score_equal_energy,
    _train_extra_trees_pseudo,
)
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import score_with_ranker
from pipeline.lineages.mother_assignment.models.feature_sets import get_feature_set

logger = logging.getLogger(__name__)

# Production defaults (configs/pipeline_config_delta_1_base.yaml → mother_assignment).
DEFAULT_TEACHER_FEATURE_SET = "ee_teacher_curated6"
DEFAULT_EXTRA_TREES_FEATURE_SET = "ee_teacher_curated6_normalized"

MotherModelKey = Literal[
    "equal_energy",
    "pseudo_extra_trees_q50",
    "supervised_extra_trees",
    "hybrid_extra_trees_q75",
    "bundle",
]

DEFAULT_PSEUDO_BUNDLE_NAMES = (
    "pseudo_extra_trees_q50",
    "pseudo_extra_trees_q50_hard",
)


@dataclass(frozen=True)
class MotherModelSpec:
    key: str
    label: str
    requires_bundle: bool
    prefers_bundle: bool = False
    default_bundle_name: str | None = None


MOTHER_MODELS: dict[str, MotherModelSpec] = {
    "equal_energy": MotherModelSpec("equal_energy", "Equal-energy teacher", requires_bundle=False),
    "pseudo_extra_trees_q50": MotherModelSpec(
        "pseudo_extra_trees_q50",
        "Pseudo ExtraTrees Q50 hard (prefers bundle, else on-the-fly pseudo training)",
        requires_bundle=False,
        prefers_bundle=True,
        default_bundle_name="pseudo_extra_trees_q50",
    ),
    "supervised_extra_trees": MotherModelSpec(
        "supervised_extra_trees",
        "Supervised ExtraTrees (pretrained bundle)",
        requires_bundle=True,
        default_bundle_name="extra_trees_pooled_in_sample_all_movies_train_mov1_mov2_mov3_mov4_mov5_mov6",
    ),
    "hybrid_extra_trees_q75": MotherModelSpec(
        "hybrid_extra_trees_q75",
        "Hybrid ExtraTrees Q75 w=0.5 (pretrained bundle)",
        requires_bundle=True,
        default_bundle_name="hybrid_extra_trees_q75_w05",
    ),
    "bundle": MotherModelSpec("bundle", "Explicit bundle (--bundle-path)", requires_bundle=True),
}

DEFAULT_MOTHER_MODEL: MotherModelKey = "pseudo_extra_trees_q50"


def _try_resolve_bundle_path(
    *,
    bundle_path: Path | None,
    bundle_root: Path | None,
    bundle_name: str | None,
    fallbacks: tuple[str, ...] = (),
) -> Path | None:
    if bundle_path is not None:
        path = Path(bundle_path)
        return path if path.is_dir() else None

    env_path = os.environ.get("RESEARCH_BUNDLE_PATH")
    if env_path:
        path = Path(env_path)
        if path.is_dir():
            return path

    if bundle_root is None or bundle_name is None:
        return None
    for name in (bundle_name, *fallbacks):
        canonical = bundle_root / "_canonical" / name
        if canonical.is_dir():
            return canonical
    return None


def _resolve_bundle_path(
    *,
    bundle_path: Path | None,
    bundle_root: Path | None,
    bundle_name: str | None,
    fallbacks: tuple[str, ...] = (),
) -> Path:
    path = _try_resolve_bundle_path(
        bundle_path=bundle_path,
        bundle_root=bundle_root,
        bundle_name=bundle_name,
        fallbacks=fallbacks,
    )
    if path is not None:
        return path
    if bundle_path is not None:
        raise FileNotFoundError(f"--bundle-path not found: {bundle_path}")
    raise FileNotFoundError(
        "Model requires a pretrained bundle. Pass --bundle-path or set RESEARCH_BUNDLE_PATH."
    )


def fit_pseudo_extra_trees_q50(
    candidates: pd.DataFrame,
    *,
    expected_movies: Sequence[str] | None = None,
    seed: int = 7,
    teacher_feature_set: str = DEFAULT_TEACHER_FEATURE_SET,
    extra_trees_feature_set: str = DEFAULT_EXTRA_TREES_FEATURE_SET,
) -> tuple[Any, list[str], dict[str, float], dict[str, Any]]:
    """Train ExtraTrees on equal-energy Q50 pseudo labels pooled across all movies."""
    movies_in_data = sorted(candidates["movie"].astype(str).unique())
    if expected_movies is not None:
        missing = sorted(set(str(m) for m in expected_movies) - set(movies_in_data))
        if missing:
            raise ValueError(
                "On-the-fly pseudo_extra_trees_q50 training requires candidate features "
                f"from all requested movies. Missing: {missing}. "
                f"Present: {movies_in_data}"
            )

    feature_cols = get_feature_set(teacher_feature_set, candidates.columns)
    teacher = _score_equal_energy(candidates, feature_cols)
    events = add_event_margins_label_free(teacher)
    events["margin_top1_top2"] = events["margin"]
    thr = _fold_margin_threshold(events, THRESHOLD_QUANTILES["Q50"])
    selected, soft_weights = _pseudo_selection(events, threshold_value=thr)
    if selected.empty:
        raise ValueError("No pseudo-labelled events at Q50 threshold for on-the-fly training.")
    pseudo_train = _apply_pseudo_labels(candidates, selected)
    event_weights = {k: 1.0 for k in soft_weights}
    ranker = _train_extra_trees_pseudo(
        pseudo_train,
        feature_cols,
        extra_trees_feature_set,
        event_weights,
        seed=seed,
    )
    thresholds = {k: float(_fold_margin_threshold(events, q)) for k, q in THRESHOLD_QUANTILES.items()}
    metadata = {
        "training_movies": movies_in_data,
        "n_training_movies": len(movies_in_data),
        "n_candidate_rows": int(len(candidates)),
        "n_pseudo_events": int(len(selected)),
        "n_pseudo_train_rows": int(len(pseudo_train)),
        "pseudo_events_by_movie": {
            str(k): int(v) for k, v in selected.groupby("movie").size().items()
        },
        "pooled_across_movies": True,
    }
    logger.info(
        "pseudo_extra_trees_q50 on-the-fly: pooled training on %d movies %s (%d pseudo events)",
        metadata["n_training_movies"],
        movies_in_data,
        metadata["n_pseudo_events"],
    )
    return ranker, list(ranker.feature_cols), thresholds, metadata


class ResearchMotherRanker:
    def __init__(
        self,
        *,
        model_key: str,
        ranker: Any,
        feature_cols: list[str],
        model_type: str = "extra_trees",
        margin_thresholds: dict[str, float] | None = None,
        bundle_path: str | None = None,
        training_source: str = "unknown",
        training_metadata: dict[str, Any] | None = None,
    ):
        self.model_key = model_key
        self.ranker = ranker
        self.feature_cols = feature_cols
        self.model_type = model_type
        self.margin_thresholds = margin_thresholds or {}
        self.bundle_path = bundle_path
        self.training_source = training_source
        self.training_metadata = training_metadata or {}

    def score(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if self.model_key == "equal_energy":
            return _score_equal_energy(candidates, self.feature_cols)
        work = candidates.copy()
        if "is_manual_mother" not in work.columns:
            work["is_manual_mother"] = 0
        return score_with_ranker(work, self.ranker, self.feature_cols, model_type=self.model_type)


def build_research_ranker(
    model_key: str,
    candidates: pd.DataFrame,
    *,
    bundle_path: Path | None = None,
    bundle_root: Path | None = None,
    bundle_name: str | None = None,
    expected_movies: Sequence[str] | None = None,
    seed: int = 7,
    teacher_feature_set: str = DEFAULT_TEACHER_FEATURE_SET,
    extra_trees_feature_set: str = DEFAULT_EXTRA_TREES_FEATURE_SET,
) -> ResearchMotherRanker:
    spec = MOTHER_MODELS.get(model_key)
    if spec is None:
        raise KeyError(f"Unknown mother model {model_key!r}. Options: {sorted(MOTHER_MODELS)}")

    feature_cols = get_feature_set(teacher_feature_set, candidates.columns)

    if model_key == "equal_energy":
        return ResearchMotherRanker(
            model_key=model_key,
            ranker=None,
            feature_cols=feature_cols,
            model_type="equal_energy",
            training_source="equal_energy",
        )

    if model_key == "pseudo_extra_trees_q50":
        resolved_name = bundle_name or spec.default_bundle_name
        path = _try_resolve_bundle_path(
            bundle_path=bundle_path,
            bundle_root=bundle_root,
            bundle_name=resolved_name,
            fallbacks=DEFAULT_PSEUDO_BUNDLE_NAMES,
        )
        if path is not None:
            ranker, cols, manifest = load_bundle_ranker(path)
            mtype = str(manifest.get("model_type", "extra_trees"))
            logger.info("pseudo_extra_trees_q50: loaded pretrained bundle from %s", path)
            return ResearchMotherRanker(
                model_key=model_key,
                ranker=ranker,
                feature_cols=cols,
                model_type=mtype,
                bundle_path=str(path),
                training_source="bundle",
            )
        logger.info(
            "pseudo_extra_trees_q50: no bundle found; training on-the-fly from equal-energy Q50 "
            "pseudo labels pooled across all movies in candidate table"
        )
        ranker, cols, thresholds, train_meta = fit_pseudo_extra_trees_q50(
            candidates,
            expected_movies=expected_movies,
            seed=seed,
            teacher_feature_set=teacher_feature_set,
            extra_trees_feature_set=extra_trees_feature_set,
        )
        return ResearchMotherRanker(
            model_key=model_key,
            ranker=ranker,
            feature_cols=cols,
            model_type="extra_trees",
            margin_thresholds=thresholds,
            training_source="on_the_fly_pseudo",
            training_metadata=train_meta,
        )

    fallbacks: tuple[str, ...] = ()
    if model_key == "supervised_extra_trees":
        fallbacks = ("supervised_extra_trees_pooled",)
    elif model_key == "hybrid_extra_trees_q75":
        fallbacks = ("hybrid_extra_trees_q75_w05", "hybrid_q75_w0.5")

    resolved_name = bundle_name or spec.default_bundle_name
    path = _resolve_bundle_path(
        bundle_path=bundle_path,
        bundle_root=bundle_root,
        bundle_name=resolved_name,
        fallbacks=fallbacks,
    )
    ranker, cols, manifest = load_bundle_ranker(path)
    mtype = str(manifest.get("model_type", "extra_trees"))
    return ResearchMotherRanker(
        model_key=model_key if model_key != "bundle" else str(manifest.get("bundle_name", "bundle")),
        ranker=ranker,
        feature_cols=cols,
        model_type=mtype,
        bundle_path=str(path),
        training_source="bundle",
    )
