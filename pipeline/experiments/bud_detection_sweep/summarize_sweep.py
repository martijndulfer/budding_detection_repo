"""Summarize bud detection sweep outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


def trials_to_dataframe(trials: Iterable[Mapping[str, Any]], *, phase: str) -> pd.DataFrame:
    """Convert trial result mappings into a flat DataFrame for reporting."""
    rows: list[dict[str, Any]] = []
    for trial in trials:
        row: dict[str, Any] = {
            "trial_number": trial.get("number", trial.get("trial_number")),
            "phase": phase,
            "recall_macro": trial.get("recall_macro"),
            "precision_macro": trial.get("precision_macro"),
            "f1_macro": trial.get("f1_macro"),
            "recall_min": trial.get("recall_min"),
            "n_pred_events_total": trial.get("n_pred_events_total"),
            "n_reference_events_total": trial.get("n_reference_events_total"),
            "objective_value": trial.get("objective_value"),
            "status": trial.get("status", "complete"),
            "runtime_seconds": trial.get("runtime_seconds"),
            "trial_dir": trial.get("trial_dir"),
            "warning_flags": json.dumps(trial.get("warning_flags", [])),
            "params_json": json.dumps(trial.get("params", trial.get("param_overrides", {}))),
        }
        for movie_row in trial.get("per_movie", []):
            movie = movie_row.get("movie", "unknown")
            for key in ("recall", "precision", "true_positives", "false_negatives", "false_positives", "n_pipeline_events", "n_manual_events"):
                row[f"{movie}_{key}"] = movie_row.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_trial(trials: Iterable[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Return best completed trial by objective value with recall tie-break."""
    candidates = [t for t in trials if t.get("status", "complete") == "complete"]
    if not candidates:
        return None
    return max(candidates, key=lambda t: (float(t.get("objective_value", float("-inf"))), float(t.get("recall_min", 0.0))))


def select_trials_by_objective(
    trials: Iterable[Mapping[str, Any]],
    *,
    min_recall_floor: float = 0.45,
    min_precision_floor: float = 0.40,
) -> dict[str, Mapping[str, Any] | None]:
    """
    Pick recall-, precision-, and joint-oriented bests from completed trial rows.

    ``joint_optimum`` maximizes ``f1_macro`` with recall floor guardrail.
    """
    candidates = [t for t in trials if t.get("status", "complete") == "complete"]
    if not candidates:
        return {"recall_optimum": None, "precision_optimum": None, "joint_optimum": None}

    def _score(t: Mapping[str, Any], key: str, default: float = float("-inf")) -> float:
        return float(t.get(key, default))

    recall_pool = [t for t in candidates if _score(t, "recall_min") >= min_recall_floor] or candidates
    precision_pool = [t for t in candidates if _score(t, "recall_macro") >= min_recall_floor] or candidates
    joint_pool = [t for t in candidates if _score(t, "recall_min") >= min_recall_floor] or candidates

    recall_opt = max(
        recall_pool,
        key=lambda t: (_score(t, "recall_macro"), _score(t, "recall_min"), _score(t, "f1_macro")),
    )
    precision_opt = max(
        precision_pool,
        key=lambda t: (_score(t, "precision_macro"), _score(t, "recall_macro"), _score(t, "f1_macro")),
    )
    joint_opt = max(
        joint_pool,
        key=lambda t: (_score(t, "f1_macro"), _score(t, "recall_macro"), _score(t, "precision_macro")),
    )
    if _score(precision_opt, "precision_macro") < min_precision_floor:
        precision_opt = max(
            candidates,
            key=lambda t: (_score(t, "precision_macro"), _score(t, "recall_macro")),
        )
    return {
        "recall_optimum": recall_opt,
        "precision_optimum": precision_opt,
        "joint_optimum": joint_opt,
    }


def export_pareto_trials(study: Any, out_path: str | Path) -> pd.DataFrame:
    """Export Pareto-optimal trials from a multi-objective Optuna study."""
    import optuna

    out_path = Path(out_path)
    rows: list[dict[str, Any]] = []
    for trial in study.best_trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        values = trial.values or ()
        rows.append(
            {
                "trial_number": trial.number,
                "recall_macro": values[0] if len(values) > 0 else trial.user_attrs.get("recall_macro"),
                "precision_macro": values[1] if len(values) > 1 else trial.user_attrs.get("precision_macro"),
                "trial_dir": trial.user_attrs.get("trial_dir"),
                "params_json": json.dumps(trial.user_attrs.get("params", {})),
            }
        )
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def write_multi_best_artifacts(
    *,
    out_dir: Path,
    phase: str,
    selections: Mapping[str, Mapping[str, Any] | None],
    base_config: Mapping[str, Any],
) -> None:
    """Write recall/precision/joint best configs under ``out_dir/best_{role}/``."""
    for role, trial in selections.items():
        if trial is None:
            continue
        role_dir = out_dir / f"best_{role.replace('_optimum', '')}"
        write_best_artifacts(
            out_dir=role_dir,
            phase=phase,
            best_trial=trial,
            base_config=base_config,
        )


def write_best_artifacts(
    *,
    out_dir: Path,
    phase: str,
    best_trial: Mapping[str, Any],
    base_config: Mapping[str, Any],
) -> None:
    """Write canonical best-config, params, metrics, and markdown summary files."""
    from pipeline.experiments.bud_detection_sweep.config import write_trial_config

    out_dir.mkdir(parents=True, exist_ok=True)
    params = best_trial.get("params", best_trial.get("param_overrides", {}))
    write_trial_config(base_config, params, out_dir / "best_config.json")
    with (out_dir / "best_params.json").open("w", encoding="utf-8") as handle:
        json.dump(params, handle, indent=2)
    metrics = {k: best_trial.get(k) for k in (
        "objective_value", "recall_macro", "precision_macro", "f1_macro", "recall_min",
        "n_pred_events_total", "n_reference_events_total", "warning_flags", "trial_dir",
    )}
    with (out_dir / "best_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    lines = [
        f"# Best trial — phase `{phase}`",
        "",
        "## Params",
        "```json",
        json.dumps(params, indent=2),
        "```",
        "",
        "## Metrics",
        f"- objective: {metrics.get('objective_value')}",
        f"- recall_macro: {metrics.get('recall_macro')}",
        f"- precision_macro: {metrics.get('precision_macro')}",
        f"- recall_min: {metrics.get('recall_min')}",
        f"- warnings: {metrics.get('warning_flags')}",
        "",
        "## Rerun",
        f"Use `{out_dir / 'best_config.json'}` as frozen input for the next phase or full pipeline.",
        "",
    ]
    (out_dir / "best_trial_summary.md").write_text("\n".join(lines), encoding="utf-8")
