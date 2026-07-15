"""Bootstrap and paired-test utilities for experiment result comparisons."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import event_correctness, topk_accuracy


def bootstrap_topk_ci(
    pred: pd.DataFrame,
    *,
    k: int = 1,
    n_bootstrap: int = 10000,
    seed: int = 7,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Estimate top-k accuracy confidence interval by event-level bootstrapping."""
    rng = np.random.default_rng(seed)
    ev = event_correctness(pred, k=k)
    col = f"top{k}_correct"
    if ev.empty:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_events": 0}
    vals = ev[col].to_numpy(dtype=float)
    n = len(vals)
    samples = np.empty(int(n_bootstrap), dtype=float)
    for i in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        samples[i] = vals[idx].mean()
    return {
        "estimate": float(vals.mean()),
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
        "n_events": int(n),
    }


def paired_bootstrap_difference_ci(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    k: int = 1,
    n_bootstrap: int = 10000,
    seed: int = 7,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Estimate CI and sign p-value for paired top-k accuracy difference (A-B)."""
    rng = np.random.default_rng(seed)
    a = event_correctness(pred_a, k=k)
    b = event_correctness(pred_b, k=k)
    col = f"top{k}_correct"
    merged = a.merge(b, on=["movie", "event_id"], suffixes=("_a", "_b"))
    if merged.empty:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan"), "n_events": 0}
    diff = merged[f"{col}_a"].to_numpy(float) - merged[f"{col}_b"].to_numpy(float)
    n = len(diff)
    samples = np.empty(int(n_bootstrap), dtype=float)
    for i in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        samples[i] = diff[idx].mean()
    observed = float(diff.mean())
    # Simple bootstrap sign p-value. Use as descriptive uncertainty, not as sole proof.
    p_left = float(np.mean(samples <= 0.0))
    p_right = float(np.mean(samples >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_left, p_right)))
    return {
        "delta": observed,
        "ci_low": float(np.quantile(samples, alpha / 2)),
        "ci_high": float(np.quantile(samples, 1 - alpha / 2)),
        "p_two_sided": p_two,
        "n_events": int(n),
    }


def mcnemar_table(pred_a: pd.DataFrame, pred_b: pd.DataFrame, *, k: int = 1) -> Dict[str, int]:
    """Build paired-correctness contingency counts for McNemar analysis."""
    a = event_correctness(pred_a, k=k)
    b = event_correctness(pred_b, k=k)
    col = f"top{k}_correct"
    merged = a.merge(b, on=["movie", "event_id"], suffixes=("_a", "_b"))
    ca = merged[f"{col}_a"].astype(int)
    cb = merged[f"{col}_b"].astype(int)
    return {
        "both_correct": int(((ca == 1) & (cb == 1)).sum()),
        "a_correct_b_wrong": int(((ca == 1) & (cb == 0)).sum()),
        "a_wrong_b_correct": int(((ca == 0) & (cb == 1)).sum()),
        "both_wrong": int(((ca == 0) & (cb == 0)).sum()),
        "n_events": int(len(merged)),
    }


def mcnemar_exact_p_value(table: Dict[str, int]) -> float:
    """Two-sided exact McNemar p-value using the binomial distribution.

    Avoids a hard scipy dependency; uses scipy if available for numerical safety.
    """
    b = int(table["a_correct_b_wrong"])
    c = int(table["a_wrong_b_correct"])
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    try:
        from scipy.stats import binomtest

        return float(binomtest(k, n=n, p=0.5, alternative="two-sided").pvalue)
    except Exception:
        # Exact two-sided binomial with p=0.5.
        import math

        prob = 0.0
        for i in range(0, k + 1):
            prob += math.comb(n, i) * (0.5 ** n)
        return float(min(1.0, 2.0 * prob))


def permutation_paired_accuracy_test(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    k: int = 1,
    n_permutations: int = 10000,
    seed: int = 7,
) -> Dict[str, float]:
    """Run paired permutation test on event-level top-k correctness deltas."""
    rng = np.random.default_rng(seed)
    a = event_correctness(pred_a, k=k)
    b = event_correctness(pred_b, k=k)
    col = f"top{k}_correct"
    merged = a.merge(b, on=["movie", "event_id"], suffixes=("_a", "_b"))
    if merged.empty:
        return {"delta": float("nan"), "p_two_sided": float("nan"), "n_events": 0}
    va = merged[f"{col}_a"].to_numpy(float)
    vb = merged[f"{col}_b"].to_numpy(float)
    observed = float((va - vb).mean())
    null = np.empty(int(n_permutations), dtype=float)
    for i in range(int(n_permutations)):
        swap = rng.random(len(va)) < 0.5
        pa = np.where(swap, vb, va)
        pb = np.where(swap, va, vb)
        null[i] = (pa - pb).mean()
    p = float(np.mean(np.abs(null) >= abs(observed)))
    return {"delta": observed, "p_two_sided": p, "n_events": int(len(va))}
