"""Bootstrap confidence intervals for event-level ranking metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def bootstrap_top1_accuracy(
    event_pred: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
) -> dict[str, float]:
    """Event-level bootstrap CI for top-1 accuracy on labelled events."""
    if event_pred.empty or "top1_correct" not in event_pred.columns:
        return {
            "top1_accuracy": float("nan"),
            "top1_ci_low": float("nan"),
            "top1_ci_high": float("nan"),
            "n_events": 0,
            "n_bootstrap": int(n_bootstrap),
        }

    labelled = event_pred.copy()
    if "event_has_manual" in labelled.columns:
        labelled = labelled[labelled["event_has_manual"] == 1]
    if labelled.empty:
        return {
            "top1_accuracy": float("nan"),
            "top1_ci_low": float("nan"),
            "top1_ci_high": float("nan"),
            "n_events": 0,
            "n_bootstrap": int(n_bootstrap),
        }

    y = labelled["top1_correct"].astype(float).to_numpy()
    point = float(np.mean(y))
    n_events = int(len(y))
    if n_events < 2 or n_bootstrap < 1:
        return {
            "top1_accuracy": point,
            "top1_ci_low": point,
            "top1_ci_high": point,
            "n_events": n_events,
            "n_bootstrap": int(n_bootstrap),
        }

    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(n_bootstrap), dtype=float)
    for i in range(int(n_bootstrap)):
        idx = rng.integers(0, n_events, size=n_events)
        samples[i] = float(np.mean(y[idx]))

    alpha = (1.0 - float(ci)) / 2.0
    lo = float(np.quantile(samples, alpha))
    hi = float(np.quantile(samples, 1.0 - alpha))
    return {
        "top1_accuracy": point,
        "top1_ci_low": lo,
        "top1_ci_high": hi,
        "n_events": n_events,
        "n_bootstrap": int(n_bootstrap),
    }


def bootstrap_macro_mean_movie_accuracy(
    per_movie_acc: pd.DataFrame,
    *,
    movie_col: str = "movie",
    accuracy_col: str = "top1_accuracy",
    n_bootstrap: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
) -> dict[str, float]:
    """Bootstrap CI for the unweighted mean of per-movie accuracies (macro average)."""
    if per_movie_acc.empty or movie_col not in per_movie_acc.columns:
        return {
            "mean_per_movie_top1": float("nan"),
            "mean_per_movie_top1_ci_low": float("nan"),
            "mean_per_movie_top1_ci_high": float("nan"),
            "n_movies": 0,
            "n_bootstrap": int(n_bootstrap),
        }

    movies = per_movie_acc.loc[
        per_movie_acc[movie_col].astype(str) != "ALL", [movie_col, accuracy_col]
    ].dropna(subset=[accuracy_col])
    if movies.empty:
        return {
            "mean_per_movie_top1": float("nan"),
            "mean_per_movie_top1_ci_low": float("nan"),
            "mean_per_movie_top1_ci_high": float("nan"),
            "n_movies": 0,
            "n_bootstrap": int(n_bootstrap),
        }

    values = movies[accuracy_col].astype(float).to_numpy()
    point = float(np.mean(values))
    n_movies = int(len(values))
    if n_movies < 2 or n_bootstrap < 1:
        return {
            "mean_per_movie_top1": point,
            "mean_per_movie_top1_ci_low": point,
            "mean_per_movie_top1_ci_high": point,
            "n_movies": n_movies,
            "n_bootstrap": int(n_bootstrap),
        }

    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(n_bootstrap), dtype=float)
    for i in range(int(n_bootstrap)):
        idx = rng.integers(0, n_movies, size=n_movies)
        samples[i] = float(np.mean(values[idx]))

    alpha = (1.0 - float(ci)) / 2.0
    return {
        "mean_per_movie_top1": point,
        "mean_per_movie_top1_ci_low": float(np.quantile(samples, alpha)),
        "mean_per_movie_top1_ci_high": float(np.quantile(samples, 1.0 - alpha)),
        "n_movies": n_movies,
        "n_bootstrap": int(n_bootstrap),
    }


def bootstrap_per_movie_accuracy_table(
    event_pred: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Per-movie top-1 accuracy with event-level bootstrap CIs."""
    if event_pred.empty or "movie" not in event_pred.columns:
        return pd.DataFrame()

    rows: list[dict] = []
    for movie, group in event_pred.groupby(event_pred["movie"].astype(str)):
        if str(movie) == "ALL":
            continue
        stats = bootstrap_top1_accuracy(
            group,
            n_bootstrap=n_bootstrap,
            seed=seed + (hash(str(movie)) % 10_000),
            ci=ci,
        )
        rows.append(
            {
                "movie": str(movie),
                "top1_accuracy": stats["top1_accuracy"],
                "top1_ci_low": stats["top1_ci_low"],
                "top1_ci_high": stats["top1_ci_high"],
                "n_events": stats["n_events"],
            }
        )
    return pd.DataFrame(rows)


def attach_bootstrap_columns(
    pooled_df: pd.DataFrame,
    *,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Add bootstrap CI columns to pooled per-model rows using saved event predictions."""
    if pooled_df.empty or n_bootstrap < 1:
        return pooled_df

    out = pooled_df.copy()
    ci_low: list[float] = []
    ci_high: list[float] = []
    for _, row in out.iterrows():
        model_dir = Path(str(row.get("model_dir", "")))
        event_path = model_dir / "inference" / "heldout_bundle_event_predictions.csv"
        if not event_path.is_file():
            ci_low.append(float("nan"))
            ci_high.append(float("nan"))
            continue
        event_pred = pd.read_csv(event_path)
        family = str(row.get("model_family", ""))
        stats = bootstrap_top1_accuracy(
            event_pred,
            n_bootstrap=n_bootstrap,
            seed=seed + (hash(family) % 10_000),
        )
        ci_low.append(stats["top1_ci_low"])
        ci_high.append(stats["top1_ci_high"])
    out["top1_ci_low"] = ci_low
    out["top1_ci_high"] = ci_high
    return out
