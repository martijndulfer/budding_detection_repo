"""Format TAP residual sweep results for console / SLURM logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


def format_trials_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact cross-trial metrics table."""
    if not rows:
        return "(no trials)"

    df = pd.DataFrame(list(rows))
    sort_cols = ["R_macro", "P_macro", "false_positives"]
    for col in sort_cols:
        if col not in df.columns:
            sort_cols.remove(col)
    if sort_cols:
        df = df.sort_values(sort_cols, ascending=[False, False, True])

    display_cols = [
        "trial_id",
        "tap_residual_blur_sigma",
        "tap_residual_threshold_mode",
        "tap_residual_threshold_percentile",
        "R_macro",
        "P_macro",
        "R_micro",
        "P_micro",
        "true_positives",
        "false_negatives",
        "false_positives",
        "R_min",
        "P_min",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    table = df[display_cols].copy()

    for col in ("R_macro", "P_macro", "R_micro", "P_micro", "R_min", "P_min"):
        if col in table.columns:
            table[col] = table[col].map(lambda v: f"{float(v):.3f}")

    lines = ["", "Trial summary (sorted by R_macro, P_macro, FP):", table.to_string(index=False)]
    return "\n".join(lines)


def format_per_movie_table(rows: Sequence[Mapping[str, Any]], movies: Sequence[str]) -> str:
    """Render per-movie recall / precision / FP for each trial."""
    if not rows:
        return ""

    lines = ["", "Per-movie breakdown:"]
    header = f"{'trial':>5}  {'sigma':>5}  {'mode':<11}"
    for movie in movies:
        header += f"  {movie:>6}"
    lines.append(header)
    lines.append("-" * len(header))

    for row in rows:
        trial_id = int(row["trial_id"])
        sigma = float(row["tap_residual_blur_sigma"])
        mode = str(row["tap_residual_threshold_mode"])
        line = f"{trial_id:5d}  {sigma:5.2f}  {mode:<11}"
        for movie in movies:
            recall = float(row.get(f"{movie}_recall", float("nan")))
            precision = float(row.get(f"{movie}_precision", float("nan")))
            fp = int(row.get(f"{movie}_fp", 0))
            line += f"  R{recall:.2f}/P{precision:.2f}/FP{fp}"
        lines.append(line)

    return "\n".join(lines)


def format_best_summary(best: Mapping[str, Any]) -> str:
    """Render the selected best trial."""
    params = best.get("params", best)
    metrics = best.get("metrics", best)
    trial_id = best.get("trial_id", params.get("trial_id", "?"))
    sigma = params.get("tap_residual_blur_sigma", best.get("tap_residual_blur_sigma"))
    mode = params.get("tap_residual_threshold_mode", best.get("tap_residual_threshold_mode"))
    trial_dir = best.get("trial_dir", "")

    lines = [
        "",
        "Best trial:",
        f"  trial_id:  {trial_id}",
        f"  sigma:     {sigma}",
        f"  mode:      {mode}",
        f"  R_macro:   {float(metrics.get('R_macro', best.get('R_macro', float('nan')))):.3f}",
        f"  P_macro:   {float(metrics.get('P_macro', best.get('P_macro', float('nan')))):.3f}",
        f"  R_micro:   {float(metrics.get('R_micro', best.get('R_micro', float('nan')))):.3f}",
        f"  P_micro:   {float(metrics.get('P_micro', best.get('P_micro', float('nan')))):.3f}",
        f"  TP / FN / FP: {int(metrics.get('true_positives', best.get('true_positives', 0)))} / "
        f"{int(metrics.get('false_negatives', best.get('false_negatives', 0)))} / "
        f"{int(metrics.get('false_positives', best.get('false_positives', 0)))}",
    ]
    if trial_dir:
        lines.append(f"  trial_dir: {trial_dir}")
    return "\n".join(lines)


def format_winners_summary(winners: Mapping[str, Any]) -> str:
    """Render recall / precision / joint winner blocks."""
    lines = ["", "Winners:"]
    for role in ("recall_optimum", "precision_optimum", "joint_optimum"):
        entry = winners.get(role)
        if not entry:
            lines.append(f"  {role}: (none)")
            continue
        metrics = entry.get("metrics", {})
        params = entry.get("params", {})
        lines.append(
            f"  {role}: trial={entry.get('trial_id')} "
            f"R={float(metrics.get('R_macro', float('nan'))):.3f} "
            f"P={float(metrics.get('P_macro', float('nan'))):.3f} "
            f"FP={int(metrics.get('false_positives', 0))} "
            f"params={params}"
        )
    return "\n".join(lines)


def log_winners_summary(winners: Mapping[str, Any], *, logger: Any) -> None:
    logger.info(format_winners_summary(winners))


def log_phase_summary(
    *,
    phase: str,
    rows: Sequence[Mapping[str, Any]],
    winners: Mapping[str, Any],
    movies: Sequence[str],
    out_dir: Path,
    logger: Any,
) -> None:
    """Emit per-phase tables and winner summary."""
    logger.info("--- Phase %s complete ---", phase)
    logger.info(format_trials_table(rows))
    if phase == "baseline":
        logger.info(format_per_movie_table(rows, movies))
    log_winners_summary(winners, logger=logger)
    logger.info("Wrote %s", out_dir / "trials.csv")
    logger.info("Wrote %s", out_dir / "best_winners.json")


def log_sweep_summary(
    *,
    rows: Sequence[Mapping[str, Any]],
    best: Mapping[str, Any],
    movies: Sequence[str],
    out_dir: Path,
    logger: Any,
) -> None:
    """Emit full sweep summary to the logger (stdout in SLURM jobs)."""
    logger.info(format_trials_table(rows))
    logger.info(format_per_movie_table(rows, movies))
    logger.info(format_best_summary(best))
    logger.info("Wrote %s", out_dir / "trials.csv")
    logger.info("Wrote %s", out_dir / "best_params.json")


def print_summary_from_out_dir(out_dir: str | Path, movies: Sequence[str] | None = None) -> None:
    """Re-print sweep summary from saved artifacts (for SLURM post-run hook)."""
    out_dir = Path(out_dir)

    winners_path = out_dir / "best_winners.json"
    if winners_path.is_file():
        winners = json.loads(winners_path.read_text(encoding="utf-8"))
        print(format_winners_summary(winners))

    for phase in ("baseline", "threshold", "trackpy", "postfilter"):
        phase_dir = out_dir / f"phase_{phase}"
        trials_path = phase_dir / "trials.csv"
        if not trials_path.is_file():
            continue
        print(f"\n=== Phase: {phase} ===")
        df = pd.read_csv(trials_path)
        rows = df.to_dict(orient="records")
        print(format_trials_table(rows))
        if phase == "baseline" and movies:
            print(format_per_movie_table(rows, movies))
        phase_winners_path = phase_dir / "best_winners.json"
        if phase_winners_path.is_file():
            print(format_winners_summary(json.loads(phase_winners_path.read_text(encoding="utf-8"))))

    all_trials = out_dir / "trials_all_phases.csv"
    if all_trials.is_file():
        print("\n=== All phases combined ===")
        df = pd.read_csv(all_trials)
        print(format_trials_table(df.to_dict(orient="records")))

    anchor_ref = out_dir / "phase_postfilter" / "tp_size_reference.json"
    if anchor_ref.is_file():
        ref = json.loads(anchor_ref.read_text(encoding="utf-8"))
        median = ref.get("median_mean_area", float("nan"))
        median_str = f"{float(median):.1f}" if pd.notna(median) else "n/a"
        print(
            f"\nTP size reference: median_mean_area={median_str} "
            f"(n_tp={ref.get('n_tp', 0)}, n_fp={ref.get('n_fp', 0)})"
        )

    sweep_summary = out_dir / "sweep_summary.json"
    if sweep_summary.is_file():
        payload = json.loads(sweep_summary.read_text(encoding="utf-8"))
        anchor = payload.get("anchor_trial_dir")
        if anchor:
            size_summary = Path(anchor) / "size_distribution_summary.csv"
            if size_summary.is_file():
                print(f"Size distribution summary: {size_summary}")
