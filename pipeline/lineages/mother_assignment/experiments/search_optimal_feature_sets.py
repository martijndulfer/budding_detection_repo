#!/usr/bin/env python3
"""Search for compact, interpretable mother-assignment feature subsets via LOMO."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mother_assignment.models.data import apply_candidate_filter, events_with_manual_present, load_candidate_table, validate_candidate_table
from mother_assignment.models.evaluate import evaluate_lomo, event_top1_accuracy, event_topk_accuracy, score_and_rank
from mother_assignment.models.feature_sets import FEATURE_FAMILIES, FEATURE_SETS, get_feature_set, unique_preserving_order
from mother_assignment.models.rankers import build_ranker

PRIMARY_BIOLOGY = {
    "early_boundary_distance_min_norm",
    "birth_boundary_distance_norm",
    "early_bud_overlap_max",
    "early_bud_overlap_mean",
    "early_bud_overlap_positive_fraction",
    "birth_band_overlap",
    "early_band_overlap_mean",
    "early_close_then_separating",
    "boundary_distance_slope_norm",
    "relative_outward_motion_support",
    "relative_inward_motion_contradiction",
    "neck_corridor_ease_max",
    "neck_corridor_ease_mean",
    "neck_corridor_persistent_fraction",
    "early_neck_corridor_ease_mean",
    "line_of_sight_clear_fraction",
    "deform_local_birth",
    "deform_local_roughness_birth",
    "deform_local_roughness_pre_to_early_delta",
    "shape_circularity_drop_pre_to_early",
    "shape_axis_ratio_pre_to_early_delta",
    "shape_major_axis_bud_alignment_early_mean",
    "deform_local_bud_area_corr",
    "mother_age_norm",
    "candidate_area_plausibility",
}

CONTEXTUAL_SUPPORT = {
    "candidate_area_birth_norm",
    "centroid_proximity_norm",
    "candidate_motion_magnitude_norm",
    "relative_motion_magnitude_norm",
    "bud_motion_magnitude_norm",
    "relative_tangential_motion_norm",
    "neck_corridor_cost_mean",
    "neck_reference_cost_mean",
    "line_of_sight_blocked_fraction",
    "lifetime_bud_overlap_max",
    "lifetime_bud_overlap_mean",
    "lifetime_bud_overlap_positive_fraction",
    "candidate_too_young_penalty",
}

QC_OR_VALIDITY = {
    "motion_validity",
    "neck_corridor_valid_frame_fraction",
    "neck_corridor_occluded_fraction_mean",
    "neck_reference_n_valid_mean",
    "candidate_deformation_valid_fraction",
    "deform_local_bud_area_corr_valid",
}

RISKY_OR_EXCLUDED = {
    "motion_boundary_normal_y",
    "motion_boundary_normal_x",
}

BIOLOGICAL_ROLE: dict[str, str] = {}
for feat in PRIMARY_BIOLOGY:
    BIOLOGICAL_ROLE[feat] = "primary_biology"
for feat in CONTEXTUAL_SUPPORT:
    BIOLOGICAL_ROLE[feat] = "contextual_support"
for feat in QC_OR_VALIDITY:
    BIOLOGICAL_ROLE[feat] = "qc_or_validity"
for feat in RISKY_OR_EXCLUDED:
    BIOLOGICAL_ROLE[feat] = "risky_or_excluded"

FEATURE_TO_FAMILY: dict[str, str] = {}
for family, cols in FEATURE_FAMILIES.items():
    for col in cols:
        FEATURE_TO_FAMILY[col] = family

EXHAUSTIVE_MAX_COMBINATIONS = 200_000
EXHAUSTIVE_COMPACT_MAX_COMBINATIONS = 1_200_000
SEARCH_MODES = (
    "greedy_forward",
    "greedy_backward",
    "beam",
    "random",
    "exhaustive_small",
    "exhaustive_compact",
    "thesis_neighbor",
)


def _feature_tuple(features: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(set(features)))


def _features_json(features: Sequence[str]) -> str:
    return json.dumps(list(features))


@dataclass
class SearchConfig:
    model: str = "pairwise_logreg"
    candidate_filter: str = "none"
    seed: int = 7
    max_iter: int = 100_000
    class_weight: str | None = "balanced"
    top2_weight: float = 0.25
    size_penalty: float = 0.0015
    context_penalty: float = 0.001
    tune_c_search: bool = False
    tune_c_final: bool = True
    c_values: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class Evaluator:
    candidates: pd.DataFrame
    available: set[str]
    config: SearchConfig
    cache: dict[tuple[str, ...], dict[str, Any]] = field(default_factory=dict)
    eval_count: int = 0
    labelled: pd.DataFrame = field(init=False)
    movies: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.labelled = events_with_manual_present(self.candidates)
        self.movies = sorted(self.labelled["movie"].unique())

    def _fast_lomo_metrics(self, feature_cols: Sequence[str]) -> dict[str, float] | None:
        """Fixed-C LOMO for search loops (much faster than full tune-C evaluate_lomo)."""
        predictions: list[pd.DataFrame] = []
        for test_movie in self.movies:
            train_df = self.labelled[self.labelled["movie"] != test_movie]
            test_df = self.labelled[self.labelled["movie"] == test_movie]
            if train_df["is_manual_mother"].nunique() < 2:
                continue
            ranker = build_ranker(
                self.config.model,
                C=1.0,
                seed=self.config.seed,
                max_iter=self.config.max_iter,
                class_weight=self.config.class_weight,
            )
            ranker.fit(train_df, feature_cols)
            predictions.append(score_and_rank(test_df, ranker, feature_cols))
        if not predictions:
            return None
        pred_all = pd.concat(predictions, ignore_index=True)
        labelled = pred_all[pred_all["event_has_manual"] == 1]
        n_events = int(labelled.groupby(["movie", "event_id"]).ngroups)
        mean_candidates = (
            float(labelled.groupby(["movie", "event_id"]).size().mean()) if n_events else float("nan")
        )
        return {
            "top1_accuracy": event_top1_accuracy(pred_all),
            "top2_accuracy": event_topk_accuracy(pred_all, 2),
            "top3_accuracy": event_topk_accuracy(pred_all, 3),
            "mean_candidates_per_event": mean_candidates,
        }

    def evaluate(
        self,
        features: Sequence[str],
        *,
        search_mode: str,
        subset_id: str,
        tune_c: bool | None = None,
    ) -> dict[str, Any] | None:
        feats = [f for f in features if f in self.available]
        if not feats:
            return None
        key = _feature_tuple(feats)
        if key in self.cache:
            row = dict(self.cache[key])
            row["search_mode"] = search_mode
            row["subset_id"] = subset_id
            return row

        tune = self.config.tune_c_search if tune_c is None else tune_c
        try:
            validate_candidate_table(self.candidates, feats)
        except ValueError:
            return None

        if tune:
            _, summary, _ = evaluate_lomo(
                self.candidates,
                feats,
                model_name=self.config.model,
                feature_set=f"search_{len(feats)}",
                candidate_filter=self.config.candidate_filter,
                C_values=list(self.config.c_values),
                seed=self.config.seed,
                max_iter=self.config.max_iter,
                class_weight=self.config.class_weight,
                tune_c=True,
            )
            if summary.empty:
                return None
            all_row = summary[summary["test_movie"] == "ALL"]
            if all_row.empty:
                return None
            metrics = all_row.iloc[0].to_dict()
        else:
            metrics = self._fast_lomo_metrics(feats)
            if metrics is None:
                return None

        family_counts = {f: 0 for f in FEATURE_FAMILIES}
        role_counts = {
            "primary_biology": 0,
            "contextual_support": 0,
            "qc_or_validity": 0,
            "risky_or_excluded": 0,
            "unknown": 0,
        }
        for feat in feats:
            family = FEATURE_TO_FAMILY.get(feat, "unknown")
            if family in family_counts:
                family_counts[family] += 1
            role = BIOLOGICAL_ROLE.get(feat, "unknown")
            role_counts[role] = role_counts.get(role, 0) + 1

        top1 = float(metrics["top1_accuracy"])
        top2 = float(metrics["top2_accuracy"])
        top3 = float(metrics.get("top3_accuracy", np.nan))
        n_features = len(feats)
        n_context = role_counts["contextual_support"]
        objective = (
            top1
            + self.config.top2_weight * top2
            - self.config.size_penalty * n_features
            - self.config.context_penalty * n_context
        )

        row = {
            "search_mode": search_mode,
            "subset_id": subset_id,
            "n_features": n_features,
            "features_json": _features_json(feats),
            "features": list(feats),
            "top1_accuracy": top1,
            "top2_accuracy": top2,
            "top3_accuracy": top3,
            "mean_candidates_per_event": float(metrics.get("mean_candidates_per_event", np.nan)),
            "objective_score": objective,
            "constraint_passed_loose": check_constraints(feats, "loose"),
            "constraint_passed_family_balanced": check_constraints(feats, "family_balanced"),
            **{f"family_{k}": v for k, v in family_counts.items()},
            **{f"role_{k}": v for k, v in role_counts.items()},
        }
        self.cache[key] = row
        self.eval_count += 1
        if self.eval_count % 25 == 0:
            print(
                f"  evaluated {self.eval_count} subsets (latest n={n_features}, top1={top1:.3f})",
                flush=True,
            )
        return dict(row)


def constraint_seed_subsets(constraints: str, available: set[str]) -> list[tuple[str, ...]]:
    """Valid multi-feature seeds for constrained search."""
    if constraints == "none":
        return []
    seeds: list[tuple[str, ...]] = []
    for name in ("bio_core_8", "stable_pruned_5", "stable_pruned_10", "stable_pruned_15", "stable_pruned_20"):
        if name not in FEATURE_SETS:
            continue
        feats = [f for f in FEATURE_SETS[name] if f in available]
        if feats and check_constraints(feats, constraints):
            seeds.append(_feature_tuple(feats))
    # dedupe preserving order
    seen: set[tuple[str, ...]] = set()
    out: list[tuple[str, ...]] = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def check_constraints(features: Sequence[str], mode: str) -> bool:
    if mode == "none":
        return True
    feats = set(features)
    family = lambda name: sum(1 for f in feats if FEATURE_TO_FAMILY.get(f) == name)
    roles = lambda name: sum(1 for f in feats if BIOLOGICAL_ROLE.get(f) == name)

    if mode == "loose":
        return (
            family("contact_geometry") >= 1
            and (family("image_neck") >= 1 or family("candidate_deformation") >= 1)
            and roles("qc_or_validity") <= 4
        )
    if mode == "family_balanced":
        has_motion_or_deform = family("candidate_deformation") >= 1 or family("motion") >= 1
        has_plaus = (
            family("mother_plausibility") >= 1
            or "candidate_area_birth_norm" in feats
            or "candidate_area_plausibility" in feats
        )
        return (
            family("contact_geometry") >= 2
            and family("image_neck") >= 1
            and has_plaus
            and has_motion_or_deform
            and roles("qc_or_validity") <= 3
            and roles("contextual_support") <= 6
        )
    raise ValueError(f"Unknown biological constraint mode: {mode!r}")


def build_candidate_pool(
    *,
    candidates: pd.DataFrame,
    mode: str,
    pool_size: int,
    custom_features: Sequence[str] | None,
    run_root: Path | None,
    allow_risky: bool,
) -> list[str]:
    available = set(candidates.columns)
    pool: list[str] = []

    def add(cols: Iterable[str]) -> None:
        for c in cols:
            if c in available and c not in pool:
                if c in RISKY_OR_EXCLUDED and not allow_risky:
                    continue
                pool.append(c)

    if mode == "custom":
        add(custom_features or [])
    elif mode == "stable_v3_all":
        add(get_feature_set("stable_features_v3", candidates.columns))
    elif mode == "stable_pruned_20_plus_bio_core":
        for name in ("stable_pruned_20", "stable_pruned_15", "stable_pruned_10", "stable_pruned_5", "bio_core_8"):
            if name in FEATURE_SETS:
                add(get_feature_set(name, candidates.columns))
            elif run_root is not None:
                json_path = run_root / "pruning_analysis" / f"{name}.json"
                if json_path.exists():
                    payload = json.loads(json_path.read_text(encoding="utf-8"))
                    add(payload.get("features", []))
        add(custom_features or [])
    elif mode == "scoring_top_k":
        if run_root is None:
            raise ValueError("scoring_top_k requires --run-root with pruning_analysis/feature_scoring.csv")
        scoring_path = run_root / "pruning_analysis" / "feature_scoring.csv"
        if not scoring_path.exists():
            raise FileNotFoundError(f"Missing feature scoring table: {scoring_path}")
        scoring = pd.read_csv(scoring_path)
        score_col = "prune_score" if "prune_score" in scoring.columns else "mean"
        top = scoring.sort_values(score_col, ascending=False).head(pool_size)["feature"].tolist()
        add(top)
        add(get_feature_set("bio_core_8", candidates.columns))
        add(custom_features or [])
    else:
        raise ValueError(f"Unknown candidate pool mode: {mode!r}")

    if not pool:
        raise ValueError("Candidate pool is empty after filtering.")
    return pool[:pool_size] if mode != "custom" and mode != "stable_v3_all" else pool


def _sort_key(row: Mapping[str, Any]) -> tuple:
    return (
        -float(row["top1_accuracy"]),
        -float(row["top2_accuracy"]),
        float(row["n_features"]),
        -float(row["objective_score"]),
    )


def greedy_forward(
    evaluator: Evaluator,
    pool: Sequence[str],
    *,
    min_size: int,
    max_size: int,
    constraints: str,
) -> list[dict[str, Any]]:
    seeds = constraint_seed_subsets(constraints, evaluator.available)
    if seeds:
        selected = list(seeds[0])
    else:
        selected = []
    rows: list[dict[str, Any]] = []
    if selected:
        row = evaluator.evaluate(selected, search_mode="greedy_forward", subset_id="gf_seed")
        if row:
            rows.append(row)
    remaining = [f for f in pool if f not in selected]
    start_step = len(selected) if selected else 0
    for step in range(start_step + 1, max_size + 1):
        best_row = None
        best_feats: list[str] = []
        for feat in remaining:
            trial = selected + [feat]
            if constraints != "none" and not check_constraints(trial, constraints):
                continue
            row = evaluator.evaluate(trial, search_mode="greedy_forward", subset_id=f"gf_{step}_{feat}")
            if row is None:
                continue
            if best_row is None or _sort_key(row) < _sort_key(best_row):
                best_row = row
                best_feats = trial
        if best_row is None:
            break
        selected = best_feats
        remaining = [f for f in remaining if f not in selected]
        rows.append(best_row)
        if step >= min_size and step > 1:
            prev = rows[-2]
            if float(best_row["top1_accuracy"]) - float(prev["top1_accuracy"]) < 0.003:
                break
    return rows


def greedy_backward(
    evaluator: Evaluator,
    start_features: Sequence[str],
    *,
    min_size: int,
    constraints: str,
) -> list[dict[str, Any]]:
    selected = list(start_features)
    rows: list[dict[str, Any]] = []
    row = evaluator.evaluate(selected, search_mode="greedy_backward", subset_id=f"gb_start_{len(selected)}")
    if row:
        rows.append(row)
    step = 0
    while len(selected) > min_size:
        step += 1
        best_row = None
        best_feats: list[str] | None = None
        for feat in selected:
            trial = [f for f in selected if f != feat]
            if constraints != "none" and not check_constraints(trial, constraints):
                continue
            r = evaluator.evaluate(trial, search_mode="greedy_backward", subset_id=f"gb_{step}_drop_{feat}")
            if r is None:
                continue
            if best_row is None or _sort_key(r) < _sort_key(best_row):
                best_row = r
                best_feats = trial
        if best_feats is None:
            break
        selected = best_feats
        rows.append(best_row)
    return rows


def beam_search(
    evaluator: Evaluator,
    pool: Sequence[str],
    *,
    min_size: int,
    max_size: int,
    beam_width: int,
    constraints: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    beam: list[tuple[str, ...]] = []
    seeds = constraint_seed_subsets(constraints, evaluator.available)
    if seeds:
        for subset in seeds:
            row = evaluator.evaluate(subset, search_mode="beam", subset_id=f"beam_seed_{len(subset)}")
            if row:
                rows.append(row)
                beam.append(subset)
        beam = sorted(set(beam), key=lambda b: _sort_key(evaluator.cache[b]))[:beam_width]

    if not beam:
        for feat in pool:
            trial = (feat,)
            if constraints != "none" and not check_constraints(trial, constraints):
                continue
            row = evaluator.evaluate(trial, search_mode="beam", subset_id=f"beam_1_{feat}")
            if row:
                rows.append(row)
                beam.append(trial)
        beam = sorted(set(beam), key=lambda b: _sort_key(evaluator.cache[b]))[:beam_width]

    for size in range(2, max_size + 1):
        candidates: dict[tuple[str, ...], dict[str, Any]] = {}
        for subset in beam:
            used = set(subset)
            for feat in pool:
                if feat in used:
                    continue
                trial = tuple(sorted(subset + (feat,)))
                if trial in candidates:
                    continue
                if constraints != "none" and not check_constraints(trial, constraints):
                    continue
                row = evaluator.evaluate(trial, search_mode="beam", subset_id=f"beam_{size}_{feat}")
                if row:
                    candidates[trial] = row
                    rows.append(row)
        if not candidates:
            break
        ranked = sorted(candidates.values(), key=_sort_key)
        beam = [tuple(r["features"]) for r in ranked[:beam_width]]
    return rows


def random_search(
    evaluator: Evaluator,
    pool: Sequence[str],
    *,
    min_size: int,
    max_size: int,
    n_random: int,
    constraints: str,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    while len(rows) < n_random and attempts < n_random * 20:
        attempts += 1
        size = rng.randint(min_size, max_size)
        trial = tuple(sorted(rng.sample(list(pool), size)))
        if trial in seen:
            continue
        seen.add(trial)
        if constraints != "none" and not check_constraints(trial, constraints):
            continue
        row = evaluator.evaluate(trial, search_mode="random", subset_id=f"rand_{len(rows)}")
        if row:
            rows.append(row)
    return rows


def parse_search_modes(modes: str) -> list[str]:
    if modes == "all":
        return list(SEARCH_MODES)
    out: list[str] = []
    for part in modes.split(","):
        mode = part.strip()
        if not mode:
            continue
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode {mode!r}; expected one of {SEARCH_MODES}")
        out.append(mode)
    return out


def build_compact_exhaustive_pool(
    pool: Sequence[str],
    available: set[str],
    reference_feats: Sequence[str],
) -> list[str]:
    """Pool for exhaustive n<=13 audit: stable_pruned_20 plus reference (thesis) features."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add(cols: Iterable[str]) -> None:
        for col in cols:
            if col in available and col not in seen:
                seen.add(col)
                ordered.append(col)

    if "stable_pruned_20" in FEATURE_SETS:
        add(FEATURE_SETS["stable_pruned_20"])
    add(reference_feats)
    add(pool)
    return ordered


def exhaustive_small(
    evaluator: Evaluator,
    pool: Sequence[str],
    *,
    max_size: int,
    constraints: str,
    force: bool,
    max_combinations: int = EXHAUSTIVE_MAX_COMBINATIONS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pool_list = list(pool)
    for size in range(1, max_size + 1):
        n_comb = 1
        if size <= len(pool_list):
            n_comb = math.comb(len(pool_list), size)
        if n_comb > max_combinations and not force:
            print(f"  skip exhaustive size={size}: {n_comb} combinations > {max_combinations}")
            continue
        idx = 0
        for combo in itertools.combinations(pool_list, size):
            idx += 1
            if constraints != "none" and not check_constraints(combo, constraints):
                continue
            row = evaluator.evaluate(combo, search_mode="exhaustive_small", subset_id=f"ex_{size}_{idx}")
            if row:
                rows.append(row)
    return rows


def exhaustive_compact(
    evaluator: Evaluator,
    pool: Sequence[str],
    *,
    min_size: int,
    max_size: int,
    constraints: str,
    force: bool,
    max_combinations: int = EXHAUSTIVE_COMPACT_MAX_COMBINATIONS,
) -> list[dict[str, Any]]:
    """Exhaustive search on compact pool for n<=max_size using fast LOMO (no C tuning)."""
    rows: list[dict[str, Any]] = []
    pool_list = list(pool)
    print(
        f"  exhaustive_compact pool ({len(pool_list)}): {', '.join(pool_list)}",
        flush=True,
    )
    for size in range(min_size, max_size + 1):
        if size > len(pool_list):
            continue
        n_comb = math.comb(len(pool_list), size)
        if n_comb > max_combinations and not force:
            print(
                f"  skip exhaustive_compact size={size}: {n_comb} combinations > {max_combinations}",
                flush=True,
            )
            continue
        print(f"  exhaustive_compact size={size}: {n_comb} combinations", flush=True)
        idx = 0
        for combo in itertools.combinations(pool_list, size):
            idx += 1
            if constraints != "none" and not check_constraints(combo, constraints):
                continue
            row = evaluator.evaluate(
                combo,
                search_mode="exhaustive_compact",
                subset_id=f"ec_{size}_{idx}",
                tune_c=False,
            )
            if row:
                rows.append(row)
    return rows


def thesis_neighbor_search(
    evaluator: Evaluator,
    reference_feats: Sequence[str],
    pool: Sequence[str],
    *,
    constraints: str,
    max_swaps: int = 2,
) -> list[dict[str, Any]]:
    """1- and 2-swap neighbors of the reference set at fixed n (fast thesis optimality check)."""
    ref = [f for f in reference_feats if f in evaluator.available]
    if not ref:
        return []
    ref_set = set(ref)
    extras = [f for f in pool if f not in ref_set and f in evaluator.available]
    n_ref = len(ref)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()

    def try_subset(feats: Sequence[str], subset_id: str) -> None:
        key = _feature_tuple(feats)
        if key in seen:
            return
        seen.add(key)
        if len(feats) != n_ref:
            return
        if constraints != "none" and not check_constraints(feats, constraints):
            return
        row = evaluator.evaluate(
            feats,
            search_mode="thesis_neighbor",
            subset_id=subset_id,
            tune_c=False,
        )
        if row:
            rows.append(row)

    try_subset(ref, "thesis_ref")
    for drop_count in range(1, max_swaps + 1):
        for drop in itertools.combinations(ref, drop_count):
            remaining = [f for f in ref if f not in drop]
            add_count = drop_count
            if len(remaining) + add_count != n_ref:
                continue
            for add in itertools.combinations(extras, add_count):
                trial = remaining + list(add)
                try_subset(trial, f"thesis_swap{drop_count}_{len(rows)}")
    return rows


def audit_reference_subset(
    results: pd.DataFrame,
    reference: Mapping[str, Any] | None,
    *,
    max_size: int = 13,
    comparable_tolerance: float = 0.005,
    constraint_mode: str = "family_balanced",
) -> dict[str, Any]:
    """Compare reference (thesis_final_13) against fast-LOMO search results with n<=max_size."""
    audit: dict[str, Any] = {
        "max_size": max_size,
        "comparable_tolerance": comparable_tolerance,
        "constraint_mode": constraint_mode,
        "evaluation": "fast_lomo_no_c_tuning",
    }
    if reference is None:
        audit["error"] = "missing reference evaluation"
        return audit

    ref_top1 = float(reference["top1_accuracy"])
    ref_json = reference.get("features_json")
    if not ref_json:
        feats = reference.get("features")
        if feats:
            ref_json = _features_json(feats)
    ref_n = int(reference["n_features"])
    audit["reference_top1"] = ref_top1
    audit["reference_n_features"] = ref_n
    audit["reference_features_json"] = ref_json

    if results.empty:
        audit["thesis_is_best_at_n"] = {}
        audit["comparable_subsets"] = []
        audit["best_by_n"] = []
        return audit

    fast_modes = {
        "reference",
        "baseline",
        "beam",
        "greedy_forward",
        "greedy_backward",
        "random",
        "exhaustive_small",
        "exhaustive_compact",
        "thesis_neighbor",
    }
    df = results[results["search_mode"].isin(fast_modes)].copy()
    if constraint_mode in {"loose", "family_balanced"}:
        col = f"constraint_passed_{constraint_mode}"
        if col in df.columns:
            df = df[df[col].astype(bool)]

    df = df[df["n_features"] <= max_size]
    if reference and ref_json:
        if df.empty or ref_json not in set(df["features_json"].astype(str)):
            ref_row = dict(reference)
            ref_row["search_mode"] = "reference"
            df = pd.concat([df, pd.DataFrame([ref_row])], ignore_index=True)
    if df.empty:
        audit["thesis_is_best_at_n"] = {ref_n: True}
        audit["comparable_subsets"] = []
        audit["best_by_n"] = []
        return audit

    best_by_n_rows: list[dict[str, Any]] = []
    for n, group in df.groupby("n_features"):
        best = group.sort_values(
            ["top1_accuracy", "top2_accuracy", "objective_score"],
            ascending=[False, False, False],
        ).iloc[0]
        best_by_n_rows.append(
            {
                "n_features": int(n),
                "top1_accuracy": float(best["top1_accuracy"]),
                "top2_accuracy": float(best["top2_accuracy"]),
                "features_json": best["features_json"],
                "subset_id": best.get("subset_id"),
                "search_mode": best.get("search_mode"),
            }
        )
    audit["best_by_n"] = sorted(best_by_n_rows, key=lambda r: r["n_features"])

    size_ref = df[df["n_features"] == ref_n].drop_duplicates(subset=["features_json"])
    if size_ref.empty:
        audit["thesis_is_best_at_n"] = {ref_n: None}
        audit["thesis_rank_at_n"] = {ref_n: None}
    else:
        ranked = size_ref.sort_values(
            ["top1_accuracy", "top2_accuracy", "objective_score"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        best_top1 = float(ranked.iloc[0]["top1_accuracy"])
        ref_rows = ranked[ranked["features_json"] == ref_json]
        if ref_rows.empty:
            audit["thesis_is_best_at_n"] = {ref_n: None}
            audit["thesis_rank_at_n"] = {ref_n: None}
            audit["best_at_reference_n"] = {
                "top1_accuracy": best_top1,
                "features_json": ranked.iloc[0]["features_json"],
                "subset_id": ranked.iloc[0].get("subset_id"),
            }
        else:
            ref_rank = None
            ref_row = None
            for rank, (_, candidate) in enumerate(ranked.iterrows(), start=1):
                if candidate["features_json"] == ref_json:
                    ref_rank = rank
                    ref_row = candidate
                    break
            best_row = ranked.iloc[0]
            best_top1 = float(best_row["top1_accuracy"])
            audit["thesis_is_best_at_n"] = {
                ref_n: ref_rank == 1 and ref_row is not None and float(ref_row["top1_accuracy"]) >= best_top1 - 1e-9
            }
            audit["thesis_rank_at_n"] = {ref_n: ref_rank}
            audit["n_subsets_at_reference_n"] = int(len(ranked))
            audit["best_at_reference_n"] = {
                "top1_accuracy": best_top1,
                "features_json": best_row["features_json"],
                "subset_id": best_row.get("subset_id"),
                "delta_vs_reference": best_top1 - ref_top1,
            }

    threshold = ref_top1 - comparable_tolerance
    comparable: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        top1 = float(row["top1_accuracy"])
        if top1 < threshold:
            continue
        n_feat = int(row["n_features"])
        comparable.append(
            {
                "n_features": n_feat,
                "top1_accuracy": top1,
                "delta_vs_reference": top1 - ref_top1,
                "within_tolerance": top1 >= threshold,
                "smaller_than_reference": n_feat < ref_n,
                "features_json": row["features_json"],
                "subset_id": row.get("subset_id"),
                "search_mode": row.get("search_mode"),
                "is_reference": row["features_json"] == ref_json,
            }
        )
    comparable.sort(
        key=lambda r: (-float(r["top1_accuracy"]), int(r["n_features"]), str(r["features_json"])),
    )
    audit["comparable_subsets"] = comparable[:50]
    audit["n_comparable_within_tolerance"] = len(comparable)
    audit["n_smaller_comparable"] = sum(1 for r in comparable if r["smaller_than_reference"])
    return audit


def load_cache(path: Path) -> dict[tuple[str, ...], dict[str, Any]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    cache: dict[tuple[str, ...], dict[str, Any]] = {}
    for _, row in df.iterrows():
        feats = json.loads(row["features_json"])
        key = _feature_tuple(feats)
        cache[key] = row.to_dict()
        cache[key]["features"] = list(feats)
    return cache


def save_cache(path: Path, cache: Mapping[tuple[str, ...], Mapping[str, Any]]) -> None:
    if not cache:
        return
    rows = []
    for row in cache.values():
        out = {k: v for k, v in row.items() if k != "features"}
        rows.append(out)
    pd.DataFrame(rows).to_csv(path, index=False)


def best_by_size(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    rows = []
    for n, group in results.groupby("n_features"):
        best_obj = group.sort_values(
            ["objective_score", "top1_accuracy", "top2_accuracy"],
            ascending=[False, False, False],
        ).iloc[0]
        best_top1 = group.sort_values(
            ["top1_accuracy", "top2_accuracy", "n_features"],
            ascending=[False, False, True],
        ).iloc[0]
        rows.append({**best_obj.to_dict(), "selection_criterion": "objective_score"})
        if best_top1["subset_id"] != best_obj["subset_id"]:
            rows.append({**best_top1.to_dict(), "selection_criterion": "top1_accuracy"})
    return pd.DataFrame(rows)


def pareto_front(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    uniq = results.drop_duplicates(subset=["features_json"]).copy()
    uniq = uniq.sort_values(["top1_accuracy", "top2_accuracy"], ascending=[False, False]).reset_index(drop=True)
    keep: list[int] = []
    for i, row in uniq.iterrows():
        dominated = False
        for j, other in uniq.iterrows():
            if j == i:
                continue
            if (
                float(other["top1_accuracy"]) >= float(row["top1_accuracy"])
                and int(other["n_features"]) <= int(row["n_features"])
                and (
                    float(other["top1_accuracy"]) > float(row["top1_accuracy"])
                    or int(other["n_features"]) < int(row["n_features"])
                )
            ):
                dominated = True
                break
        if not dominated:
            keep.append(int(i))
    return uniq.iloc[keep].reset_index(drop=True)


def pick_best_subset(
    results: pd.DataFrame,
    *,
    constraints: str,
) -> dict[str, Any] | None:
    if results.empty:
        return None
    df = results.copy()
    if constraints != "none":
        col = f"constraint_passed_{constraints}" if constraints in {"loose", "family_balanced"} else None
        if col and col in df.columns:
            df = df[df[col].astype(bool)]
    if df.empty:
        return None
    row = df.sort_values(
        ["top1_accuracy", "top2_accuracy", "objective_score", "n_features"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return row.to_dict()


def reevaluate_best(
    evaluator: Evaluator,
    features: Sequence[str],
    *,
    label: str,
) -> dict[str, Any]:
    return evaluator.evaluate(
        features,
        search_mode="final_refit",
        subset_id=label,
        tune_c=evaluator.config.tune_c_final,
    )


def write_selected_feature_sets_py(
    path: Path,
    empirical: Mapping[str, Any] | None,
    biological: Mapping[str, Any] | None,
) -> None:
    lines = ["# Copy into feature_sets.py", ""]
    if empirical:
        feats = json.loads(empirical["features_json"])
        n = len(feats)
        lines.extend(
            [
                f'FEATURE_SETS["empirical_optimal_{n}"] = [',
                *[f'    "{f}",' for f in feats],
                "]",
                "",
            ]
        )
    if biological:
        feats = json.loads(biological["features_json"])
        n = len(feats)
        lines.extend(
            [
                f'FEATURE_SETS["biological_optimal_{n}"] = [',
                *[f'    "{f}",' for f in feats],
                "]",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _thesis_audit_markdown(audit: Mapping[str, Any], reference_name: str) -> list[str]:
    lines = [
        "## Reference audit (fast LOMO, no C tuning)",
        "",
        f"Reference set: `{reference_name}` | max n={audit.get('max_size', '?')} | "
        f"tolerance={audit.get('comparable_tolerance', 0):.3f}",
        "",
    ]
    if audit.get("error"):
        lines.append(f"_Audit failed: {audit['error']}_")
        return lines

    ref_top1 = audit.get("reference_top1")
    if ref_top1 is not None:
        lines.append(f"- Reference Top-1: {float(ref_top1):.1%} (n={audit.get('reference_n_features')})")

    best_at_n = audit.get("best_at_reference_n") or {}
    if best_at_n:
        delta = float(best_at_n.get("delta_vs_reference", 0.0))
        lines.append(
            f"- Best at n={audit.get('reference_n_features')}: {float(best_at_n['top1_accuracy']):.1%} "
            f"(delta vs reference: {delta:+.3f})"
        )

    thesis_best = audit.get("thesis_is_best_at_n") or {}
    ref_n = audit.get("reference_n_features")
    if ref_n in thesis_best:
        rank = (audit.get("thesis_rank_at_n") or {}).get(ref_n)
        n_at = audit.get("n_subsets_at_reference_n")
        if thesis_best[ref_n] is True:
            lines.append(f"- **thesis_final_{ref_n} is the best size-{ref_n} subset** among {n_at} evaluated.")
        elif thesis_best[ref_n] is False:
            lines.append(
                f"- thesis_final_{ref_n} is **not** the top size-{ref_n} subset "
                f"(rank {rank} of {n_at})."
            )
        else:
            lines.append(f"- Could not rank thesis at n={ref_n} (not in evaluated pool).")

    n_smaller = audit.get("n_smaller_comparable", 0)
    n_comp = audit.get("n_comparable_within_tolerance", 0)
    lines.extend(
        [
            f"- Comparable subsets (within tolerance): {n_comp} total, {n_smaller} with n < {ref_n}",
            "",
            "### Best by n (fast LOMO)",
            "",
        ]
    )
    for row in audit.get("best_by_n", []):
        lines.append(
            f"- n={row['n_features']}: Top-1={float(row['top1_accuracy']):.1%} "
            f"({row.get('search_mode', '?')})"
        )

    lines.extend(["", "### Comparable subsets (n<=max, within tolerance)", ""])
    shown = 0
    for row in audit.get("comparable_subsets", []):
        if row.get("is_reference"):
            continue
        feats = json.loads(row["features_json"])
        lines.append(
            f"- n={row['n_features']}: Top-1={float(row['top1_accuracy']):.1%} "
            f"(delta {float(row['delta_vs_reference']):+.3f}) — {', '.join(feats)}"
        )
        shown += 1
        if shown >= 15:
            break
    if shown == 0:
        lines.append("_No alternative subsets within tolerance._")
    lines.append("")
    return lines


def write_markdown_report(
    path: Path,
    *,
    reference: Mapping[str, Any] | None,
    baseline: Mapping[str, Any] | None,
    best_by_size_df: pd.DataFrame,
    pareto: pd.DataFrame,
    empirical: Mapping[str, Any] | None,
    biological: Mapping[str, Any] | None,
    pool: Sequence[str],
    config: SearchConfig,
    n_evaluated: int,
    thesis_audit: Mapping[str, Any] | None = None,
    reference_feature_set: str = "reference",
) -> None:
    lines = [
        "# Feature subset search report",
        "",
        f"Model: `{config.model}` | Candidate filter: `{config.candidate_filter}`",
        f"Pool size: {len(pool)} | Subsets evaluated: {n_evaluated}",
        "",
        "## Reference performance",
        "",
    ]
    if reference:
        lines.append(
            f"- {reference_feature_set}: Top-1={reference['top1_accuracy']:.1%}, "
            f"Top-2={reference['top2_accuracy']:.1%}, n={reference['n_features']}"
        )
    if baseline:
        lines.append(
            f"- bio_core_8: Top-1={baseline['top1_accuracy']:.1%}, "
            f"Top-2={baseline['top2_accuracy']:.1%}, n={baseline['n_features']}"
        )
    lines.extend(["", "## Best empirical subset", ""])
    if empirical:
        lines.extend(_subset_block(empirical))
    else:
        lines.append("_None found._")
    lines.extend(["", "## Best biological subset (family_balanced)", ""])
    if biological:
        lines.extend(_subset_block(biological))
    else:
        lines.append("_None found._")
    lines.extend(["", "## Best by feature count", ""])
    if not best_by_size_df.empty:
        show = best_by_size_df[
            best_by_size_df["selection_criterion"] == "top1_accuracy"
        ][["n_features", "top1_accuracy", "top2_accuracy", "objective_score", "features_json"]]
        lines.append(show.to_markdown(index=False))
    lines.extend(["", "## Pareto front (Top-1 vs size)", ""])
    if not pareto.empty:
        show = pareto[["n_features", "top1_accuracy", "top2_accuracy", "features_json"]].head(20)
        lines.append(show.to_markdown(index=False))
    if thesis_audit:
        lines.extend(["", * _thesis_audit_markdown(thesis_audit, reference_feature_set)])
    lines.extend(
        [
            "",
            "## Thesis interpretation",
            "",
            "The search optimizes LOMO Top-1 with a secondary Top-2 term and parsimony penalties. "
            "Empirical subsets maximize raw ranking accuracy; biological subsets additionally satisfy "
            "family-balanced interpretability constraints. Compare both against bio_core_8 (explanation) "
            "and stable_features_v3 (maximum robustness).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _subset_block(row: Mapping[str, Any]) -> list[str]:
    feats = json.loads(row["features_json"])
    lines = [
        f"- Top-1: {float(row['top1_accuracy']):.1%}",
        f"- Top-2: {float(row['top2_accuracy']):.1%}",
        f"- Features ({len(feats)}): {', '.join(feats)}",
        "",
        "By family:",
    ]
    for family in FEATURE_FAMILIES:
        count = int(row.get(f"family_{family}", 0))
        if count:
            members = [f for f in feats if FEATURE_TO_FAMILY.get(f) == family]
            lines.append(f"- {family}: {count} ({', '.join(members)})")
    return lines


def run_search(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = apply_candidate_filter(load_candidate_table(args.candidates), args.candidate_filter)
    pool = build_candidate_pool(
        candidates=candidates,
        mode=args.candidate_pool_mode,
        pool_size=args.candidate_pool_size,
        custom_features=args.custom_features,
        run_root=args.run_root,
        allow_risky=args.allow_risky,
    )
    print(f"Candidate pool ({len(pool)}): {', '.join(pool)}")

    config = SearchConfig(
        model=args.model,
        candidate_filter=args.candidate_filter,
        seed=args.seed,
        top2_weight=args.top2_weight,
        size_penalty=args.size_penalty,
        context_penalty=args.context_penalty,
        tune_c_search=False,
        tune_c_final=True,
    )
    cache_path = out_dir / "feature_subset_search_cache.csv"
    cache = load_cache(cache_path) if args.cache_scores else {}
    evaluator = Evaluator(
        candidates=candidates,
        available=set(candidates.columns),
        config=config,
        cache=cache,
    )

    reference_feats = get_feature_set(args.reference_feature_set, candidates.columns)
    baseline_feats = get_feature_set(args.baseline_feature_set, candidates.columns)
    reference = evaluator.evaluate(
        reference_feats,
        search_mode="reference",
        subset_id="reference",
        tune_c=False,
    )
    baseline = evaluator.evaluate(
        baseline_feats,
        search_mode="baseline",
        subset_id="baseline",
        tune_c=False,
    )

    constraints = args.biological_constraints
    all_rows: list[dict[str, Any]] = []
    modes_list = parse_search_modes(args.search_mode)
    compact_pool = build_compact_exhaustive_pool(pool, evaluator.available, reference_feats)
    print(
        f"Compact exhaustive pool ({len(compact_pool)}): {', '.join(compact_pool)}",
        flush=True,
    )

    start_set = reference_feats if "stable" in args.reference_feature_set else pool
    if "stable_pruned_20" in FEATURE_SETS:
        start_set = get_feature_set("stable_pruned_20", candidates.columns)

    for mode in modes_list:
        print(f"Search mode: {mode}")
        if mode == "greedy_forward":
            all_rows.extend(
                greedy_forward(
                    evaluator, pool, min_size=args.min_size, max_size=args.max_size, constraints=constraints
                )
            )
        elif mode == "greedy_backward":
            all_rows.extend(
                greedy_backward(evaluator, start_set, min_size=args.min_size, constraints=constraints)
            )
        elif mode == "beam":
            all_rows.extend(
                beam_search(
                    evaluator,
                    pool,
                    min_size=args.min_size,
                    max_size=args.max_size,
                    beam_width=args.beam_width,
                    constraints=constraints,
                )
            )
        elif mode == "random":
            all_rows.extend(
                random_search(
                    evaluator,
                    pool,
                    min_size=args.min_size,
                    max_size=args.max_size,
                    n_random=args.n_random,
                    constraints=constraints,
                    seed=args.seed,
                )
            )
        elif mode == "exhaustive_small":
            all_rows.extend(
                exhaustive_small(
                    evaluator,
                    pool,
                    max_size=min(7, args.max_size),
                    constraints=constraints,
                    force=args.force_exhaustive,
                    max_combinations=args.exhaustive_max_combinations,
                )
            )
        elif mode == "exhaustive_compact":
            all_rows.extend(
                exhaustive_compact(
                    evaluator,
                    compact_pool,
                    min_size=args.min_size,
                    max_size=min(args.max_size, 13),
                    constraints=constraints,
                    force=args.force_exhaustive,
                    max_combinations=args.exhaustive_compact_max_combinations,
                )
            )
        elif mode == "thesis_neighbor":
            all_rows.extend(
                thesis_neighbor_search(
                    evaluator,
                    reference_feats,
                    compact_pool,
                    constraints=constraints,
                    max_swaps=args.thesis_neighbor_swaps,
                )
            )

    results = pd.DataFrame(all_rows).drop_duplicates(subset=["features_json", "search_mode"], keep="first")
    if "features" in results.columns:
        results = results.drop(columns=["features"])
    if args.cache_scores:
        save_cache(cache_path, evaluator.cache)

    empirical_pick = pick_best_subset(results, constraints="none")
    biological_pick = pick_best_subset(results, constraints="family_balanced")

    if empirical_pick:
        empirical_pick = reevaluate_best(evaluator, json.loads(empirical_pick["features_json"]), label="empirical_final")
    if biological_pick:
        biological_pick = reevaluate_best(
            evaluator, json.loads(biological_pick["features_json"]), label="biological_final"
        )

    results.to_csv(out_dir / "feature_subset_search_results.csv", index=False)
    best_size_df = best_by_size(results)
    best_size_df.to_csv(out_dir / "best_by_size.csv", index=False)
    pareto = pareto_front(results)
    pareto.to_csv(out_dir / "pareto_front.csv", index=False)

    thesis_audit = audit_reference_subset(
        results,
        reference,
        max_size=min(args.max_size, 13),
        comparable_tolerance=args.comparable_tolerance,
        constraint_mode=constraints if constraints in {"loose", "family_balanced"} else "family_balanced",
    )
    (out_dir / "thesis_audit.json").write_text(
        json.dumps(thesis_audit, indent=2, default=str),
        encoding="utf-8",
    )

    if empirical_pick:
        (out_dir / "best_empirical_subset.json").write_text(json.dumps(empirical_pick, indent=2, default=str), encoding="utf-8")
    if biological_pick:
        (out_dir / "best_biological_subset.json").write_text(
            json.dumps(biological_pick, indent=2, default=str), encoding="utf-8"
        )

    write_selected_feature_sets_py(out_dir / "selected_feature_sets.py.txt", empirical_pick, biological_pick)
    write_markdown_report(
        out_dir / "FEATURE_SUBSET_SEARCH.md",
        reference=reference,
        baseline=baseline,
        best_by_size_df=best_size_df,
        pareto=pareto,
        empirical=empirical_pick,
        biological=biological_pick,
        pool=pool,
        config=config,
        n_evaluated=evaluator.eval_count,
        thesis_audit=thesis_audit,
        reference_feature_set=args.reference_feature_set,
    )

    meta = {
        "candidate_pool": pool,
        "compact_exhaustive_pool": compact_pool,
        "n_evaluated": evaluator.eval_count,
        "reference": reference,
        "baseline": baseline,
        "empirical": empirical_pick,
        "biological": biological_pick,
        "thesis_audit": thesis_audit,
    }
    (out_dir / "search_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run-root", type=Path, default=None)
    p.add_argument("--model", default="pairwise_logreg")
    p.add_argument("--candidate-filter", default="none")
    p.add_argument("--reference-feature-set", default="stable_features_v3")
    p.add_argument("--baseline-feature-set", default="bio_core_8")
    p.add_argument(
        "--candidate-pool-mode",
        default="stable_pruned_20_plus_bio_core",
        choices=["stable_pruned_20_plus_bio_core", "stable_v3_all", "scoring_top_k", "custom"],
    )
    p.add_argument("--candidate-pool-size", type=int, default=30)
    p.add_argument("--custom-features", nargs="*", default=None)
    p.add_argument(
        "--search-mode",
        default="beam,exhaustive_compact,thesis_neighbor",
        help="Comma-separated modes, or 'all'",
    )
    p.add_argument("--max-size", type=int, default=20)
    p.add_argument("--min-size", type=int, default=3)
    p.add_argument("--beam-width", type=int, default=50)
    p.add_argument("--n-random", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--top2-weight", type=float, default=0.25)
    p.add_argument("--size-penalty", type=float, default=0.0015)
    p.add_argument("--context-penalty", type=float, default=0.001)
    p.add_argument(
        "--comparable-tolerance",
        type=float,
        default=0.005,
        help="Top-1 margin below reference still counted as comparable (fast LOMO).",
    )
    p.add_argument("--exhaustive-max-combinations", type=int, default=EXHAUSTIVE_MAX_COMBINATIONS)
    p.add_argument(
        "--exhaustive-compact-max-combinations",
        type=int,
        default=EXHAUSTIVE_COMPACT_MAX_COMBINATIONS,
    )
    p.add_argument("--thesis-neighbor-swaps", type=int, default=2)
    p.add_argument(
        "--biological-constraints",
        default="family_balanced",
        choices=["none", "loose", "family_balanced"],
    )
    p.add_argument("--cache-scores", action="store_true")
    p.add_argument("--allow-risky", action="store_true")
    p.add_argument("--force-exhaustive", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = run_search(args)
    print(f"Wrote outputs to: {args.out}")
    if meta.get("empirical"):
        e = meta["empirical"]
        print(
            f"Best empirical: n={e['n_features']} top1={float(e['top1_accuracy']):.1%} "
            f"top2={float(e['top2_accuracy']):.1%}"
        )
    if meta.get("biological"):
        b = meta["biological"]
        print(
            f"Best biological: n={b['n_features']} top1={float(b['top1_accuracy']):.1%} "
            f"top2={float(b['top2_accuracy']):.1%}"
        )
    audit = meta.get("thesis_audit") or {}
    if audit.get("reference_top1") is not None:
        ref_n = audit.get("reference_n_features")
        is_best = (audit.get("thesis_is_best_at_n") or {}).get(ref_n)
        rank = (audit.get("thesis_rank_at_n") or {}).get(ref_n)
        n_comp = audit.get("n_comparable_within_tolerance", 0)
        n_small = audit.get("n_smaller_comparable", 0)
        print(
            f"Thesis audit (fast LOMO): ref top1={float(audit['reference_top1']):.1%}; "
            f"best at n={ref_n} is thesis={is_best} (rank {rank}); "
            f"comparable={n_comp} (smaller n={n_small})"
        )


if __name__ == "__main__":
    main()
