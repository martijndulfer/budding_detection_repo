"""Model-family registry for thesis results (equal-energy, supervised, pseudo, hybrid)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

DEFAULT_PAIRWISE_FEATURE_SET = "thesis_final_13"
DEFAULT_NORMALIZED_FEATURE_SET = "thesis_final_13_normalized"
DEFAULT_EE6_FEATURE_SET = "ee_teacher_curated6"
DEFAULT_EE6_NORMALIZED_FEATURE_SET = "ee_teacher_curated6_normalized"

DEFAULT_MODEL_FAMILIES: List[Dict[str, Any]] = [
    {
        "id": "equal_energy",
        "kind": "label_free",
        "label": "Equal-energy teacher (untrained)",
        "model": "untrained_equal_energy",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
    },
    {
        "id": "pairwise_logreg",
        "kind": "supervised",
        "label": "Supervised pairwise logistic",
        "model": "pairwise_logreg",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
    },
    {
        "id": "supervised_extra_trees",
        "kind": "supervised",
        "label": "Supervised ExtraTrees",
        "model": "extra_trees",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
    },
    {
        "id": "pseudo_extra_trees_q50",
        "kind": "pseudo",
        "label": "Pseudo ExtraTrees Q50 hard",
        "model": "extra_trees",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
        "threshold": "Q50",
    },
    {
        "id": "pseudo_extra_trees_q50_ee6",
        "kind": "pseudo",
        "label": "Pseudo ExtraTrees Q50 (EE teacher curated 6)",
        "model": "extra_trees",
        "feature_set": DEFAULT_EE6_FEATURE_SET,
        "normalized_feature_set": DEFAULT_EE6_NORMALIZED_FEATURE_SET,
        "threshold": "Q50",
    },
    {
        "id": "pseudo_extra_trees_q75",
        "kind": "pseudo",
        "label": "Pseudo ExtraTrees Q75 hard",
        "model": "extra_trees",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
        "threshold": "Q75",
    },
    {
        "id": "pseudo_extra_trees_q90",
        "kind": "pseudo",
        "label": "Pseudo ExtraTrees Q90 hard",
        "model": "extra_trees",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
        "threshold": "Q90",
    },
    {
        "id": "hybrid_extra_trees_q75_w05",
        "kind": "hybrid",
        "label": "Hybrid ExtraTrees Q75 w=0.5",
        "model": "extra_trees",
        "feature_set": DEFAULT_PAIRWISE_FEATURE_SET,
        "normalized_feature_set": DEFAULT_NORMALIZED_FEATURE_SET,
        "threshold": "Q75",
        "pseudo_weight": 0.5,
    },
]


@dataclass(frozen=True)
class ModelFamilySpec:
    """One ranker family to train (if needed) and evaluate with held-out bundles."""

    id: str
    kind: str  # label_free | supervised | pseudo | hybrid
    label: str
    model: str
    feature_set: str
    normalized_feature_set: str = DEFAULT_NORMALIZED_FEATURE_SET
    teacher_feature_set: str | None = None
    threshold: str = "Q50"
    pseudo_weight: float = 0.5
    disagreement_filter: bool = False

    @property
    def requires_training(self) -> bool:
        return self.kind != "label_free"

    def effective_feature_set(self) -> str:
        """Feature-set name stored on bundles and used for inference validation."""
        if self.kind == "label_free":
            return self.feature_set
        return self.normalized_feature_set

    def effective_teacher_feature_set(self) -> str:
        """Raw feature columns for untrained equal-energy pseudo-label teacher."""
        return self.teacher_feature_set or self.feature_set

    def metadata_model_name(self) -> str:
        return self.id


def parse_model_families(raw: Mapping[str, Any] | None) -> List[ModelFamilySpec]:
    if raw is None:
        return []
    entries = raw.get("models") if isinstance(raw, dict) and "models" in raw else raw
    if not entries:
        return []
    out: List[ModelFamilySpec] = []
    for item in entries:
        if isinstance(item, ModelFamilySpec):
            out.append(item)
            continue
        out.append(
            ModelFamilySpec(
                id=str(item["id"]),
                kind=str(item.get("kind", "supervised")),
                label=str(item.get("label", item["id"])),
                model=str(item.get("model", "pairwise_logreg")),
                feature_set=str(item.get("feature_set", DEFAULT_PAIRWISE_FEATURE_SET)),
                normalized_feature_set=str(
                    item.get("normalized_feature_set", DEFAULT_NORMALIZED_FEATURE_SET)
                ),
                teacher_feature_set=(
                    str(item["teacher_feature_set"])
                    if item.get("teacher_feature_set") is not None
                    else None
                ),
                threshold=str(item.get("threshold", "Q50")),
                pseudo_weight=float(item.get("pseudo_weight", 0.5)),
                disagreement_filter=bool(item.get("disagreement_filter", False)),
            )
        )
    return out


def get_model_family(model_id: str) -> ModelFamilySpec:
    """Resolve a model family by id (raises KeyError when unknown)."""
    for item in DEFAULT_MODEL_FAMILIES:
        if str(item["id"]) == str(model_id):
            return parse_model_families({"models": [item]})[0]
    raise KeyError(f"Unknown model family id: {model_id!r}")


def model_families_from_config(
    *,
    models_raw: List[Dict[str, Any]] | None,
    legacy_model: Any,
) -> List[ModelFamilySpec]:
    """Resolve model list from ``models:`` YAML or legacy single ``model:`` block."""
    if models_raw:
        return parse_model_families({"models": models_raw})
    return [
        ModelFamilySpec(
            id=str(legacy_model.model),
            kind="supervised",
            label=str(legacy_model.model),
            model=str(legacy_model.model),
            feature_set=str(legacy_model.feature_set),
        )
    ]
