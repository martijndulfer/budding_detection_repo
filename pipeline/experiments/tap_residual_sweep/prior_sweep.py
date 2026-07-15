"""Load anchor parameters from a completed TAP residual sweep."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_prior_sweep_best(prior_sweep_dir: str | Path) -> dict[str, Any]:
    """
    Read best trial metadata from a finished sweep directory.

    Supports ``best_params.json`` (legacy) or ``best_winners.json`` / ``trials.csv``.
    """
    prior_sweep_dir = Path(prior_sweep_dir)
    best_params = prior_sweep_dir / "best_params.json"
    if best_params.is_file():
        payload = json.loads(best_params.read_text(encoding="utf-8"))
        params = dict(payload.get("params", {}))
        return {
            "trial_id": int(payload.get("trial_id", 0)),
            "trial_dir": Path(str(payload.get("trial_dir", prior_sweep_dir / "trial_000"))),
            "blur_sigma": float(params.get("tap_residual_blur_sigma", 5.78)),
            "threshold_mode": str(params.get("tap_residual_threshold_mode", "stack_mean")),
            "metrics": dict(payload.get("metrics", {})),
            "source": str(prior_sweep_dir),
        }

    winners_path = prior_sweep_dir / "best_winners.json"
    if winners_path.is_file():
        winners = json.loads(winners_path.read_text(encoding="utf-8"))
        recall = winners.get("recall_optimum") or winners.get("joint_optimum")
        if recall:
            params = dict(recall.get("params", {}))
            return {
                "trial_id": int(recall.get("trial_id", 0)),
                "trial_dir": Path(str(recall.get("trial_dir", ""))),
                "blur_sigma": float(params.get("tap_residual_blur_sigma", 5.78)),
                "threshold_mode": str(params.get("tap_residual_threshold_mode", "stack_mean")),
                "metrics": dict(recall.get("metrics", {})),
                "source": str(prior_sweep_dir),
            }

    trials_csv = prior_sweep_dir / "trials.csv"
    if trials_csv.is_file():
        df = pd.read_csv(trials_csv)
        if df.empty:
            raise ValueError(f"No trials in {trials_csv}")
        best = df.sort_values(
            ["R_macro", "P_macro", "false_positives"],
            ascending=[False, False, True],
        ).iloc[0]
        return {
            "trial_id": int(best["trial_id"]),
            "trial_dir": Path(str(best["trial_dir"])),
            "blur_sigma": float(best.get("tap_residual_blur_sigma", 5.78)),
            "threshold_mode": str(best.get("tap_residual_threshold_mode", "stack_mean")),
            "metrics": {
                "R_macro": float(best.get("R_macro", float("nan"))),
                "P_macro": float(best.get("P_macro", float("nan"))),
            },
            "source": str(prior_sweep_dir),
        }

    phase_trials = prior_sweep_dir / "phase_baseline" / "trials.csv"
    if phase_trials.is_file():
        return load_prior_sweep_best(prior_sweep_dir / "phase_baseline")

    raise FileNotFoundError(
        f"Could not resolve prior sweep best trial under {prior_sweep_dir}"
    )
