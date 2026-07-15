"""Diagnostic plots for interior-path neck features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from pipeline.lineages.mother_assignment.features.interior_path_neck import (
    InteriorPathDiagnostics,
    extract_interior_path_diagnostics,
    merged_interior_path_config,
)
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

COLOR_BUD = "#e63946"
COLOR_FOCAL = "#00b4d8"
COLOR_PATH = "#ffd166"
COLOR_REF = "#b0b0b0"
COLOR_CORRIDOR = "#f4a261"


def _normalize_for_display(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return np.zeros((1, 1), dtype=float)
    p1, p99 = np.percentile(crop, [1, 99])
    den = max(1e-9, float(p99 - p1))
    return np.clip((crop - p1) / den, 0.0, 1.0)


def _draw_path(ax: plt.Axes, path: Sequence[tuple[int, int]], color: str, *, linewidth: float, alpha: float = 1.0) -> None:
    if not path:
        return
    ys = [p[0] for p in path]
    xs = [p[1] for p in path]
    ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha)


def _draw_panel(
    ax: plt.Axes,
    avg_image: np.ndarray,
    diag: InteriorPathDiagnostics,
    *,
    phase: str,
    candidate_cell_id: int,
    rank: int,
    is_manual: bool,
) -> None:
    display = _normalize_for_display(avg_image)
    ax.imshow(display, cmap="gray", vmin=0.0, vmax=1.0)

    if phase == "early":
        corridor = diag.early_corridor
        cand_core = diag.early_candidate_core
        bud_core = diag.early_bud_core
        path = diag.early_path
        ref_paths = diag.early_reference_paths
        ease = diag.features.get("avg_early_interior_path_ease", 0.0)
    else:
        corridor = diag.late_corridor
        cand_core = diag.late_candidate_core
        bud_core = diag.late_bud_core
        path = diag.late_path
        ref_paths = diag.late_reference_paths
        ease = diag.features.get("avg_late_interior_path_ease", 0.0)

    if corridor is not None and np.any(corridor):
        overlay = np.zeros((*display.shape, 4), dtype=float)
        overlay[corridor] = (1.0, 0.7, 0.3, 0.12)
        ax.imshow(overlay)
    if cand_core is not None and np.any(cand_core):
        ax.contour(np.where(cand_core, 1.0, 0.0), levels=[0.5], colors=[COLOR_FOCAL], linewidths=1.6)
    if bud_core is not None and np.any(bud_core):
        ax.contour(np.where(bud_core, 1.0, 0.0), levels=[0.5], colors=[COLOR_BUD], linewidths=1.6)
    for ref in ref_paths:
        _draw_path(ax, ref, COLOR_REF, linewidth=0.8, alpha=0.7)
    _draw_path(ax, path, COLOR_PATH, linewidth=2.0)

    title = f"{phase} · cell {candidate_cell_id} · rank {rank}"
    if is_manual:
        title += " *"
    title += f"\nease={ease:.3f}"
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def render_interior_path_diagnostic(
    data: iv2.MovieData,
    *,
    event_id: int,
    candidate_cell_id: int,
    rank: int,
    is_manual_mother: bool,
    interp_cfg: Mapping[str, Any],
    out_path: Path,
) -> InteriorPathDiagnostics | None:
    diag = extract_interior_path_diagnostics(data, event_id, candidate_cell_id, interp_cfg)
    if diag is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 8.5), dpi=150)
    _draw_panel(
        axes[0, 0],
        diag.early_avg,
        diag,
        phase="early",
        candidate_cell_id=candidate_cell_id,
        rank=rank,
        is_manual=is_manual_mother,
    )
    _draw_panel(
        axes[0, 1],
        diag.late_avg,
        diag,
        phase="late",
        candidate_cell_id=candidate_cell_id,
        rank=rank,
        is_manual=is_manual_mother,
    )
    axes[1, 0].imshow(_normalize_for_display(diag.early_cost), cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title("early cost map", fontsize=8)
    axes[1, 0].axis("off")
    axes[1, 1].imshow(_normalize_for_display(diag.late_cost), cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title("late cost map", fontsize=8)
    axes[1, 1].axis("off")

    conn = diag.features.get("interior_connection_score", 0.0)
    fig.suptitle(
        f"event {event_id} · interior path · connection={conn:.3f}",
        fontsize=11,
        y=0.98,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return diag
