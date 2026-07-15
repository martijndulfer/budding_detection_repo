"""Label-free rankers for isolated mother-assignment experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, MutableMapping, Sequence

import numpy as np
import pandas as pd

from mother_assignment.experiments.feature_validity import EXPECTED_DIRECTIONS
from mother_assignment.models.data import clean_feature_matrix


# Feature families within thesis_final_13 (used by self-supervised consistency).
THESIS_13_FAMILIES: Dict[str, List[str]] = {
    "contact": [
        "centroid_proximity_norm",
        "early_band_overlap_mean",
        "early_boundary_distance_min_norm",
        "early_bud_overlap_max",
    ],
    "plausibility": [
        "mother_age_norm",
        "candidate_area_birth_norm",
    ],
    "motion": [
        "motion_validity",
    ],
    "neck": [
        "neck_corridor_persistent_fraction",
        "line_of_sight_blocked_fraction",
        "neck_corridor_cost_mean",
    ],
    "deformation": [
        "deform_local_birth",
        "deform_local_roughness_birth",
        "shape_major_axis_bud_alignment_early_mean",
    ],
}


def feature_direction(feature: str) -> str:
    """Return ranking direction for biological energy scoring."""
    direction = EXPECTED_DIRECTIONS.get(feature, "higher")
    if direction in {"learned_or_contextual", "abs_higher"}:
        return "higher"
    return direction


def event_percentile_evidence(values: pd.Series, direction: str) -> np.ndarray:
    """Map raw feature values to within-event evidence in [0, 1]."""
    ranks = pd.to_numeric(values, errors="coerce").rank(method="average", pct=True)
    evidence = ranks.to_numpy(dtype=float)
    if direction == "lower":
        evidence = 1.0 - evidence
    return np.nan_to_num(evidence, nan=0.5)


def build_event_evidence_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Dict[tuple[str, object], np.ndarray]:
    """Return per-event evidence matrices with shape (n_candidates, n_features)."""
    evidence_by_event: Dict[tuple[str, object], np.ndarray] = {}
    for (movie, event_id), g in df.groupby(["movie", "event_id"], sort=False):
        cols = []
        for feat in feature_cols:
            direction = feature_direction(feat)
            cols.append(event_percentile_evidence(g[feat], direction))
        evidence_by_event[(str(movie), event_id)] = np.column_stack(cols)
    return evidence_by_event


def _weighted_mean_score(evidence: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute per-candidate weighted mean evidence."""
    denom = float(np.sum(weights))
    if denom <= 0:
        return np.mean(evidence, axis=1)
    return (evidence * weights.reshape(1, -1)).sum(axis=1) / denom


@dataclass
class BioEnergyRanker:
    """Hand-built biological energy model using within-event percentile evidence."""

    weights: Mapping[str, float]
    model_name: str = "untrained_bio_energy"
    uses_manual_labels: bool = False

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "BioEnergyRanker":
        """No-op: weights are fixed at construction time."""
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Score each candidate row with weighted within-event evidence."""
        clean_feature_matrix(df, feature_cols)
        weight_vec = np.asarray([float(self.weights.get(f, 1.0)) for f in feature_cols], dtype=float)
        scores = pd.Series(np.nan, index=df.index, dtype=float)

        for (_, _), g in df.groupby(["movie", "event_id"], sort=False):
            evidence_cols = []
            for feat in feature_cols:
                direction = feature_direction(feat)
                evidence_cols.append(event_percentile_evidence(g[feat], direction))
            evidence = np.column_stack(evidence_cols)
            event_scores = _weighted_mean_score(evidence, weight_vec)
            scores.loc[g.index] = event_scores
        return scores.to_numpy(dtype=float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Expose configured weights as pseudo-coefficients for reporting."""
        rows = []
        for feat in feature_cols:
            w = float(self.weights.get(feat, 1.0))
            direction = feature_direction(feat)
            sign = -1.0 if direction == "lower" else 1.0
            rows.append({"feature": feat, "coefficient": sign * w})
        return pd.DataFrame(rows)


@dataclass
class SelfSupervisedConsistencyRanker:
    """Linear energy model trained from family/perturbation consistency only."""

    seed: int = 7
    n_random_candidates: int = 40
    n_perturbation_variants: int = 2
    family_agreement_weight: float = 1.0
    perturbation_weight: float = 0.5
    dropout_prob: float = 0.15
    noise_sigma_frac: float = 0.05
    l2_weight: float = 0.01
    bio_weight_prior: Mapping[str, float] | None = None
    model_name: str = "self_supervised_consistency"
    uses_manual_labels: bool = False
    learned_weights_: np.ndarray = field(default_factory=lambda: np.array([]))
    feature_cols_: List[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> "SelfSupervisedConsistencyRanker":
        """Fit non-negative weights from consistency losses (no manual labels)."""
        clean_feature_matrix(df, feature_cols)
        self.feature_cols_ = list(feature_cols)
        evidence_by_event = build_event_evidence_matrix(df, feature_cols)
        family_masks = _family_masks(feature_cols)
        event_terms = _build_event_consistency_terms(
            evidence_by_event,
            family_masks=family_masks,
            dropout_prob=float(self.dropout_prob),
            noise_sigma_frac=float(self.noise_sigma_frac),
            n_perturbation_variants=int(self.n_perturbation_variants),
            seed=int(self.seed),
        )

        rng = np.random.default_rng(self.seed)
        n_features = len(feature_cols)
        candidates: List[np.ndarray] = [np.ones(n_features, dtype=float) / max(1, n_features)]
        if self.bio_weight_prior:
            bio = np.asarray(
                [float(self.bio_weight_prior.get(f, 1.0)) for f in feature_cols],
                dtype=float,
            )
            if bio.sum() > 0:
                candidates.append(bio / bio.sum())
        for _ in range(int(self.n_random_candidates)):
            candidates.append(rng.dirichlet(np.ones(n_features)))

        best_weights: np.ndarray | None = None
        best_loss = np.inf
        for weights in candidates:
            loss = _consistency_loss_from_terms(
                weights,
                event_terms,
                family_agreement_weight=float(self.family_agreement_weight),
                perturbation_weight=float(self.perturbation_weight),
                l2_weight=float(self.l2_weight),
                n_family_masks=max(1, len(family_masks)),
            )
            if loss < best_loss:
                best_loss = loss
                best_weights = _normalize_weights(weights)

        if best_weights is None:
            best_weights = np.ones(n_features, dtype=float) / max(1, n_features)
        self.learned_weights_ = best_weights
        return self

    def score(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """Score candidates with learned weights on within-event evidence."""
        if self.learned_weights_.size != len(feature_cols):
            raise ValueError("Ranker must be fit before scoring.")
        clean_feature_matrix(df, feature_cols)
        weight_vec = self.learned_weights_.astype(float)
        scores = pd.Series(np.nan, index=df.index, dtype=float)

        for (_, _), g in df.groupby(["movie", "event_id"], sort=False):
            evidence_cols = []
            for feat in feature_cols:
                direction = feature_direction(feat)
                evidence_cols.append(event_percentile_evidence(g[feat], direction))
            evidence = np.column_stack(evidence_cols)
            event_scores = _weighted_mean_score(evidence, weight_vec)
            scores.loc[g.index] = event_scores
        return scores.to_numpy(dtype=float)

    def coefficients(self, feature_cols: Sequence[str]) -> pd.DataFrame:
        """Return learned non-negative weights."""
        if self.learned_weights_.size != len(feature_cols):
            return pd.DataFrame({"feature": list(feature_cols), "coefficient": np.nan})
        return pd.DataFrame(
            {
                "feature": list(feature_cols),
                "coefficient": self.learned_weights_.astype(float),
            }
        )


def _family_masks(feature_cols: Sequence[str]) -> List[np.ndarray]:
    """Boolean masks selecting feature columns per biological family."""
    cols = list(feature_cols)
    col_index = {c: i for i, c in enumerate(cols)}
    masks: List[np.ndarray] = []
    for family_cols in THESIS_13_FAMILIES.values():
        idx = [col_index[c] for c in family_cols if c in col_index]
        if len(idx) < 1:
            continue
        mask = np.zeros(len(cols), dtype=bool)
        mask[idx] = True
        masks.append(mask)
    return masks


def _winner_index(scores: np.ndarray) -> int:
    if scores.size == 0:
        return 0
    return int(np.argmax(scores))


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if w.sum() <= 0:
        w = np.ones_like(w)
    return w / w.sum()


def _build_event_consistency_terms(
    evidence_by_event: Mapping[tuple[str, object], np.ndarray],
    *,
    family_masks: Sequence[np.ndarray],
    dropout_prob: float,
    noise_sigma_frac: float,
    n_perturbation_variants: int,
    seed: int,
) -> List[Dict[str, object]]:
    """Precompute per-event evidence tensors used by the consistency objective."""
    rng = np.random.default_rng(seed)
    terms: List[Dict[str, object]] = []
    for evidence in evidence_by_event.values():
        if evidence.shape[0] < 2:
            continue
        family_terms = [
            (mask, evidence[:, mask])
            for mask in family_masks
            if mask.sum() >= 1
        ]
        perturbed = []
        for _ in range(max(1, int(n_perturbation_variants))):
            drop_evidence = evidence.copy()
            drop_mask = rng.random(evidence.shape[1]) < dropout_prob
            drop_evidence[:, drop_mask] = 0.5
            noise = rng.normal(0.0, noise_sigma_frac, size=drop_evidence.shape)
            perturbed.append(np.clip(drop_evidence + noise, 0.0, 1.0))
        terms.append(
            {
                "evidence": evidence,
                "family_terms": family_terms,
                "perturbed": perturbed,
            }
        )
    return terms


def _consistency_loss_from_terms(
    weights: np.ndarray,
    event_terms: Sequence[Mapping[str, object]],
    *,
    family_agreement_weight: float,
    perturbation_weight: float,
    l2_weight: float,
    n_family_masks: int,
) -> float:
    """Consistency objective using precomputed per-event terms."""
    w = _normalize_weights(weights)
    if not event_terms:
        return 1e6

    family_loss = 0.0
    perturb_loss = 0.0
    for term in event_terms:
        evidence = term["evidence"]
        full_scores = _weighted_mean_score(evidence, w)
        full_winner = _winner_index(full_scores)

        for mask, fam_evidence in term["family_terms"]:
            fam_scores = _weighted_mean_score(fam_evidence, w[mask])
            if _winner_index(fam_scores) != full_winner:
                family_loss += 1.0

        for perturbed in term["perturbed"]:
            drop_scores = _weighted_mean_score(perturbed, w)
            if _winner_index(drop_scores) != full_winner:
                perturb_loss += 1.0

    n_events = len(event_terms)
    family_term = family_loss / (n_events * n_family_masks)
    perturb_term = perturb_loss / (n_events * max(1, len(event_terms[0]["perturbed"])))
    l2_term = float(np.sum(w * w))
    return (
        family_agreement_weight * family_term
        + perturbation_weight * perturb_term
        + l2_weight * l2_term
    )


def build_label_free_ranker(
    model_name: str,
    *,
    bio_weights: Mapping[str, float] | None = None,
    seed: int = 7,
    self_supervised_cfg: Mapping[str, object] | None = None,
) -> BioEnergyRanker | SelfSupervisedConsistencyRanker:
    """Factory for isolated label-free rankers."""
    if model_name in {"untrained_equal_energy", "untrained_equal_weight"}:
        return BioEnergyRanker(weights={}, model_name="untrained_equal_energy")

    if model_name in {"untrained_bio_energy", "untrained_bio_weight"}:
        return BioEnergyRanker(
            weights=dict(bio_weights or {}),
            model_name="untrained_bio_energy",
        )

    if model_name in {"self_supervised_consistency", "self_supervised"}:
        cfg = dict(self_supervised_cfg or {})
        return SelfSupervisedConsistencyRanker(
            seed=int(cfg.get("seed", seed)),
            n_random_candidates=int(cfg.get("n_random_candidates", 40)),
            n_perturbation_variants=int(cfg.get("n_perturbation_variants", 2)),
            family_agreement_weight=float(cfg.get("family_agreement_weight", 1.0)),
            perturbation_weight=float(cfg.get("perturbation_weight", 0.5)),
            dropout_prob=float(cfg.get("dropout_prob", 0.15)),
            noise_sigma_frac=float(cfg.get("noise_sigma_frac", 0.05)),
            l2_weight=float(cfg.get("l2_weight", 0.01)),
            bio_weight_prior=dict(cfg.get("bio_weight_prior") or {}),
        )

    raise KeyError(
        f"Unknown label-free model {model_name!r}. "
        "Use: untrained_equal_energy, untrained_bio_energy, self_supervised_consistency."
    )
