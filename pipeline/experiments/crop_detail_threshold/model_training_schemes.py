"""Model registry and training-scheme configuration for Phase 2 training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pipeline.experiments.crop_detail_threshold.run_hybrid_pseudo_label_lomo import HybridSpec
from pipeline.experiments.crop_detail_threshold.run_pseudo_label_lomo import (
    ExperimentSpec,
    THRESHOLD_QUANTILES,
    _experiment_specs,
)

MODEL_CHOICES = (
    "equal_energy_teacher",
    "supervised_extra_trees",
    "supervised_pairwise",
    "pseudo_extra_trees",
    "pseudo_pairwise",
    "hybrid_extra_trees",
    "hybrid_extra_trees_disagreement_filtered",
    "all",
)

SCHEME_CHOICES = ("lomo", "ladder", "pooled", "all")

KEY_MODELS_FOR_REPORT = [
    "equal_energy_teacher",
    "pseudo_extra_trees_Q50_hard",
    "supervised_extra_trees",
    "supervised_pairwise",
    "hybrid_extra_trees_Q75_w0.5",
    "hybrid_extra_trees_Q50_disagreement_filtered_w0.5",
]

MODEL_LABELS = {
    "equal_energy_teacher": "Equal-energy teacher",
    "pseudo_extra_trees_Q50_hard": "Pseudo ExtraTrees Q50 hard",
    "supervised_extra_trees": "Supervised ExtraTrees",
    "supervised_pairwise": "Supervised pairwise",
    "hybrid_extra_trees_Q75_w0.5": "Hybrid ExtraTrees Q75 w=0.5",
    "hybrid_extra_trees_Q50_disagreement_filtered_w0.5": "Hybrid disagreement Q50 w=0.5",
}

COMPARISON_PAIRS = [
    ("pseudo_extra_trees_Q50_hard", "equal_energy_teacher", "Pseudo ET Q50 vs teacher"),
    ("pseudo_extra_trees_Q50_hard", "supervised_extra_trees", "Pseudo ET Q50 vs supervised ET"),
    ("hybrid_extra_trees_Q75_w0.5", "supervised_extra_trees", "Hybrid Q75 w=0.5 vs supervised ET"),
    (
        "hybrid_extra_trees_Q50_disagreement_filtered_w0.5",
        "supervised_extra_trees",
        "Hybrid disagreement vs supervised ET",
    ),
    ("supervised_extra_trees", "supervised_pairwise", "Supervised ET vs pairwise"),
]


@dataclass(frozen=True)
class HybridTrainingSetting:
    threshold: str
    pseudo_weight: float
    disagreement_filter: bool = False

    @property
    def experiment_id(self) -> str:
        if self.disagreement_filter:
            return "hybrid_extra_trees_Q50_disagreement_filtered_w0.5"
        w_str = f"{self.pseudo_weight:g}"
        return f"hybrid_extra_trees_{self.threshold}_w{w_str}"


DEFAULT_HYBRID_SETTINGS = (
    HybridTrainingSetting("Q50", 0.2),
    HybridTrainingSetting("Q50", 0.3),
    HybridTrainingSetting("Q50", 0.5),
    HybridTrainingSetting("Q75", 0.5),
    HybridTrainingSetting("Q50", 0.5, disagreement_filter=True),
)


def resolve_model_groups(models: Sequence[str]) -> set[str]:
    if not models or "all" in models:
        return {c for c in MODEL_CHOICES if c != "all"}
    return set(models)


def resolve_training_schemes(scheme: str) -> set[str]:
    if scheme == "all":
        return {"lomo", "ladder", "pooled"}
    return {scheme}


def hybrid_specs_from_settings(
    settings: Sequence[HybridTrainingSetting],
    *,
    include_baselines: bool,
) -> list[HybridSpec]:
    specs: list[HybridSpec] = []
    if include_baselines:
        specs.extend(
            [
                HybridSpec("equal_energy_teacher", "equal_energy_teacher"),
                HybridSpec("pseudo_extra_trees_Q50_hard", "pseudo_only", "Q50"),
                HybridSpec("supervised_extra_trees", "supervised_only"),
            ]
        )
    for s in settings:
        if s.disagreement_filter:
            specs.append(
                HybridSpec(
                    s.experiment_id,
                    "hybrid",
                    s.threshold,
                    pseudo_weight=s.pseudo_weight,
                    disagreement_filter=True,
                )
            )
        else:
            specs.append(
                HybridSpec(
                    s.experiment_id,
                    "hybrid",
                    s.threshold,
                    pseudo_weight=s.pseudo_weight,
                )
            )
    return specs


def pseudo_experiment_specs(
    *,
    thresholds: Sequence[str],
    include_extra_trees: bool,
    include_pairwise: bool,
    modes: Sequence[str],
    include_supervised: bool,
) -> list[ExperimentSpec]:
    students: list[str] = []
    if include_extra_trees:
        students.append("extra_trees")
    if include_pairwise:
        students.append("pairwise_logreg")
    specs = _experiment_specs(thresholds, students, modes, include_supervised=include_supervised)
    renamed: list[ExperimentSpec] = []
    for s in specs:
        eid = s.experiment_id
        if s.student_model == "extra_trees" and s.threshold and s.mode:
            eid = f"pseudo_extra_trees_{s.threshold}_{s.mode}"
        elif s.student_model == "pairwise_logreg" and s.threshold and s.mode:
            eid = f"pseudo_pairwise_{s.threshold}_{s.mode}"
        renamed.append(
            ExperimentSpec(
                experiment_id=eid,
                training_signal=s.training_signal,
                student_model=s.student_model,
                threshold=s.threshold,
                mode=s.mode,
            )
        )
    return renamed


def filter_pseudo_specs(specs: list[ExperimentSpec], groups: set[str]) -> list[ExperimentSpec]:
    out: list[ExperimentSpec] = []
    for s in specs:
        if s.experiment_id == "equal_energy_teacher" and "equal_energy_teacher" in groups:
            out.append(s)
        elif s.experiment_id == "supervised_extra_trees" and "supervised_extra_trees" in groups:
            out.append(s)
        elif s.experiment_id == "supervised_pairwise" and "supervised_pairwise" in groups:
            out.append(s)
        elif s.experiment_id.startswith("pseudo_extra_trees_") and "pseudo_extra_trees" in groups:
            out.append(s)
        elif s.experiment_id.startswith("pseudo_pairwise_") and "pseudo_pairwise" in groups:
            out.append(s)
    return out


def filter_hybrid_specs(specs: list[HybridSpec], groups: set[str]) -> list[HybridSpec]:
    if "hybrid_extra_trees" not in groups and "hybrid_extra_trees_disagreement_filtered" not in groups:
        baselines = {"equal_energy_teacher", "supervised_extra_trees", "pseudo_extra_trees"}
        if groups & baselines:
            return [s for s in specs if s.experiment_id in baselines or s.experiment_id == "pseudo_extra_trees_Q50_hard"]
        return []
    out: list[HybridSpec] = []
    for s in specs:
        if s.experiment_id in {"equal_energy_teacher", "supervised_extra_trees", "pseudo_extra_trees_Q50_hard"}:
            if (
                (s.experiment_id == "equal_energy_teacher" and "equal_energy_teacher" in groups)
                or (s.experiment_id == "supervised_extra_trees" and "supervised_extra_trees" in groups)
                or (s.experiment_id == "pseudo_extra_trees_Q50_hard" and "pseudo_extra_trees" in groups)
            ):
                out.append(s)
        elif s.disagreement_filter:
            if "hybrid_extra_trees_disagreement_filtered" in groups:
                out.append(s)
        elif "hybrid_extra_trees" in groups and s.training_signal == "hybrid":
            out.append(s)
    return out


def smoke_config() -> dict[str, object]:
    return {
        "movies": ["mov1", "mov2"],
        "model_groups": {
            "equal_energy_teacher",
            "pseudo_extra_trees",
            "supervised_extra_trees",
            "hybrid_extra_trees",
        },
        "pseudo_thresholds": ("Q50",),
        "pseudo_modes": ("hard",),
        "hybrid_settings": (HybridTrainingSetting("Q75", 0.5),),
        "training_schemes": {"lomo"},
    }
