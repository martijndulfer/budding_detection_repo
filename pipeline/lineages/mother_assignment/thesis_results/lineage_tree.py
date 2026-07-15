"""Lineage tree figures: inference-only mother→daughter dependency across a movie."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from pipeline.experiments.crop_detail_threshold.research_inference.budfinder_plots import (
    GT_COLOR,
    PRED_COLOR,
)

if TYPE_CHECKING:
    from .discovery import ConditionInputs

INFERENCE_MOTHER_COLOR = PRED_COLOR
MANUAL_MOTHER_COLOR = GT_COLOR
DAUGHTER_NODE_COLOR = "#4DAF4A"
MISSING_DAUGHTER_COLOR = "#999999"
TRACK_COLOR = "#CCCCCC"


@dataclass(frozen=True)
class LineageBranch:
    event_id: int
    t_birth: int
    mother_cell_id: int
    daughter_cell_id: int | None


@dataclass(frozen=True)
class LineageLayout:
    cell_y: dict[int, float]
    cell_birth: dict[int, int]
    cell_roles: dict[int, str]
    branches: tuple[LineageBranch, ...]
    t_end: int


def _daughter_lookup(daughter_by_event: pd.DataFrame) -> dict[tuple[str, int], int]:
    if daughter_by_event is None or daughter_by_event.empty:
        return {}
    out: dict[tuple[str, int], int] = {}
    for row in daughter_by_event.itertuples(index=False):
        key = (str(row.movie), int(row.event_id))
        if pd.notna(row.daughter_cell_id):
            out[key] = int(row.daughter_cell_id)
    return out


def _event_meta(candidates_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (movie, event_id) with t_birth and optional manual labels."""
    cols = ["movie", "event_id", "t_birth"]
    for optional in ("manual_mother_cell_id", "event_has_manual"):
        if optional in candidates_df.columns:
            cols.append(optional)
    meta = candidates_df.drop_duplicates(["movie", "event_id"])[cols].copy()
    meta["movie"] = meta["movie"].astype(str)
    meta["event_id"] = pd.to_numeric(meta["event_id"], errors="coerce").astype(int)
    meta["t_birth"] = pd.to_numeric(meta["t_birth"], errors="coerce").astype(int)
    if "manual_mother_cell_id" in meta.columns:
        meta["manual_mother_cell_id"] = pd.to_numeric(
            meta["manual_mother_cell_id"], errors="coerce"
        )
    if "event_has_manual" in meta.columns:
        meta["event_has_manual"] = pd.to_numeric(
            meta["event_has_manual"], errors="coerce"
        ).fillna(0).astype(int)
    return meta


def _manual_mother_lookup(candidates_df: pd.DataFrame) -> dict[tuple[str, int], int]:
    """Manual mother labels only — events with event_has_manual and manual_mother_cell_id."""
    if "manual_mother_cell_id" not in candidates_df.columns:
        return {}
    out: dict[tuple[str, int], int] = {}
    meta = candidates_df.drop_duplicates(["movie", "event_id"])
    for row in meta.itertuples(index=False):
        if "event_has_manual" in meta.columns and int(getattr(row, "event_has_manual", 0)) != 1:
            continue
        if pd.isna(row.manual_mother_cell_id):
            continue
        out[(str(row.movie), int(row.event_id))] = int(row.manual_mother_cell_id)
    return out


def _inference_mother_lookup(candidate_pred: pd.DataFrame) -> dict[tuple[str, int], int]:
    """Pipeline top-1 mothers only — no manual or shortlist fallback."""
    top1 = candidate_pred.loc[candidate_pred["pred_rank"] == 1].copy()
    top1 = top1.dropna(subset=["candidate_cell_id"])
    out: dict[tuple[str, int], int] = {}
    for row in top1.itertuples(index=False):
        out[(str(row.movie), int(row.event_id))] = int(row.candidate_cell_id)
    return out


def build_lineage_assignments(
    *,
    movie: str,
    event_meta: pd.DataFrame,
    mother_by_event: Mapping[tuple[str, int], int],
    daughter_lookup: Mapping[tuple[str, int], int],
) -> pd.DataFrame:
    """Per-event inference mother/daughter rows for one movie."""
    sub = event_meta.loc[event_meta["movie"].astype(str) == str(movie)].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=["movie", "event_id", "t_birth", "mother_cell_id", "daughter_cell_id"]
        )
    rows: list[dict[str, Any]] = []
    for row in sub.sort_values(["t_birth", "event_id"]).itertuples(index=False):
        key = (str(movie), int(row.event_id))
        mother = mother_by_event.get(key)
        if mother is None:
            continue
        daughter = daughter_lookup.get(key)
        rows.append(
            {
                "movie": str(movie),
                "event_id": int(row.event_id),
                "t_birth": int(row.t_birth),
                "mother_cell_id": int(mother),
                "daughter_cell_id": int(daughter) if daughter is not None else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def _cell_roles_from_assignments(assignments: pd.DataFrame) -> dict[int, str]:
    mothers: set[int] = set()
    daughters: set[int] = set()
    for row in assignments.itertuples(index=False):
        if pd.notna(row.mother_cell_id):
            mothers.add(int(row.mother_cell_id))
        if pd.notna(row.daughter_cell_id):
            daughters.add(int(row.daughter_cell_id))
    roles: dict[int, str] = {}
    for cell_id in sorted(mothers | daughters):
        is_mother = cell_id in mothers
        is_daughter = cell_id in daughters
        if is_mother and is_daughter:
            roles[cell_id] = "daughter→mother"
        elif is_mother:
            roles[cell_id] = "mother"
        else:
            roles[cell_id] = "daughter"
    return roles


def layout_lineage_tree(assignments: pd.DataFrame, *, t_end: int | None = None) -> LineageLayout:
    """Assign y-tracks and budding branches in chronological order."""
    if assignments.empty:
        return LineageLayout(cell_y={}, cell_birth={}, cell_roles={}, branches=(), t_end=0)

    ordered = assignments.dropna(subset=["mother_cell_id"]).sort_values(
        ["t_birth", "event_id"], kind="mergesort"
    )
    cell_y: dict[int, float] = {}
    cell_birth: dict[int, int] = {}
    branches: list[LineageBranch] = []
    next_y = 0.0

    for row in ordered.itertuples(index=False):
        mother = int(row.mother_cell_id)
        t_birth = int(row.t_birth)
        daughter = None if pd.isna(row.daughter_cell_id) else int(row.daughter_cell_id)

        if mother not in cell_y:
            cell_y[mother] = next_y
            cell_birth[mother] = 0
            next_y += 1.0

        if daughter is not None and daughter not in cell_y:
            cell_y[daughter] = next_y
            cell_birth[daughter] = t_birth
            next_y += 1.0

        branches.append(
            LineageBranch(
                event_id=int(row.event_id),
                t_birth=t_birth,
                mother_cell_id=mother,
                daughter_cell_id=daughter,
            )
        )

    if t_end is None:
        t_end = int(ordered["t_birth"].max())
    return LineageLayout(
        cell_y=cell_y,
        cell_birth=cell_birth,
        cell_roles=_cell_roles_from_assignments(assignments),
        branches=tuple(branches),
        t_end=int(t_end),
    )


def _role_label(cell_id: int, roles: Mapping[int, str]) -> str:
    role = roles.get(cell_id, "cell")
    if role == "daughter→mother":
        return f"{cell_id} (d→m)"
    if role == "mother":
        return f"{cell_id} (M)"
    if role == "daughter":
        return f"{cell_id} (D)"
    return str(cell_id)


def _draw_lineage_tree(
    ax: plt.Axes,
    layout: LineageLayout,
    *,
    frame_interval_min: float,
    mother_node_color: str,
    empty_message: str = "No lineage assignments",
) -> None:
    if not layout.cell_y:
        ax.text(0.5, 0.5, empty_message, ha="center", va="center")
        return

    t_end = layout.t_end
    y_sorted = sorted(layout.cell_y.items(), key=lambda kv: kv[1])
    y_ticks = [y for _, y in y_sorted]
    y_labels = [_role_label(cid, layout.cell_roles) for cid, _ in y_sorted]

    for cell_id, y in y_sorted:
        t0 = layout.cell_birth.get(cell_id, 0)
        ax.plot([t0, t_end], [y, y], color=TRACK_COLOR, linewidth=1.5, zorder=1)

    for branch in layout.branches:
        y_m = layout.cell_y[branch.mother_cell_id]
        ax.scatter(
            [branch.t_birth],
            [y_m],
            s=56,
            color=mother_node_color,
            marker="o",
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )

        if branch.daughter_cell_id is None:
            ax.scatter(
                [branch.t_birth],
                [y_m],
                s=84,
                facecolors="none",
                edgecolors=MISSING_DAUGHTER_COLOR,
                linewidths=1.2,
                marker="o",
                zorder=3,
            )
            continue

        y_d = layout.cell_y[branch.daughter_cell_id]
        ax.plot(
            [branch.t_birth, branch.t_birth],
            [y_m, y_d],
            color=DAUGHTER_NODE_COLOR,
            linewidth=2.2,
            zorder=2,
        )
        ax.scatter(
            [branch.t_birth],
            [y_d],
            s=48,
            color=DAUGHTER_NODE_COLOR,
            marker="s",
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )

    ax.set_xlim(left=0, right=t_end)
    ax.set_ylim(-0.6, max(layout.cell_y.values()) + 0.6)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel(f"Time (frames; {frame_interval_min:g} min/frame)")
    ax.set_ylabel("Cell track")
    ax.grid(axis="x", alpha=0.2, linestyle=":")


def plot_lineage_tree(
    assignments: pd.DataFrame,
    out_png: Path,
    *,
    movie: str,
    crop_detail: str,
    track_version: str,
    model_label: str,
    tree_kind: str,
    frame_interval_min: float = 5.0,
    dpi: int = 300,
    t_end: int | None = None,
    n_events_drawn: int | None = None,
    n_events_reference: int | None = None,
    reference_label: str = "detected",
) -> None:
    """Lineage tree for one model and movie (inference or manual-labelled mothers)."""
    if n_events_drawn is None:
        n_events_drawn = len(assignments)
    if t_end is None and not assignments.empty:
        t_end = int(assignments["t_birth"].max())

    is_manual = tree_kind == "manual"
    mother_color = MANUAL_MOTHER_COLOR if is_manual else INFERENCE_MOTHER_COLOR
    mother_legend = (
        "Mother node — manual-labelled parent at budding"
        if is_manual
        else "Mother node — pipeline-inferred parent at budding"
    )
    kind_title = (
        "Manual-labelled mother→daughter lineage"
        if is_manual
        else "Inference-only mother→daughter lineage"
    )

    layout = layout_lineage_tree(assignments, t_end=t_end)
    n_tracks = max(len(layout.cell_y), 1)
    fig_h = max(5.0, 0.42 * n_tracks)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    _draw_lineage_tree(
        ax,
        layout,
        frame_interval_min=frame_interval_min,
        mother_node_color=mother_color,
        empty_message=f"No {tree_kind} lineage assignments",
    )

    coverage_note = ""
    if n_events_reference is not None and n_events_reference != n_events_drawn:
        coverage_note = f" ({n_events_drawn}/{n_events_reference} {reference_label} budding events)"

    fig.suptitle(
        f"{crop_detail} / {track_version} / {model_label} — {movie}\n"
        f"{kind_title}{coverage_note}",
        fontsize=11,
        y=0.98,
    )

    legend_elems = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=mother_color,
            markeredgecolor="white",
            markersize=9,
            label=mother_legend,
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=DAUGHTER_NODE_COLOR,
            markeredgecolor="white",
            markersize=8,
            label="Daughter node — inferred progeny from the bud",
        ),
        Line2D(
            [0],
            [0],
            color=DAUGHTER_NODE_COLOR,
            linewidth=2.2,
            label="Mother→daughter edge",
        ),
        Line2D(
            [0],
            [0],
            color=TRACK_COLOR,
            linewidth=1.5,
            label="Cell lifetime track",
        ),
    ]
    fig.legend(
        handles=legend_elems,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        fontsize=8,
        frameon=True,
    )
    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.14, right=0.97)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def build_geometry_context_for_inputs(
    candidates_df: pd.DataFrame,
    inputs: "ConditionInputs",
    *,
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> Any:
    from mother_assignment.models.candidate_geometry_filter import (
        DEFAULT_DAUGHTER_INFERENCE,
        geometry_filter_kwargs_from_paths,
    )

    if inputs.cell_regions_csv is None:
        raise ValueError("cell_regions_csv is required for lineage tree daughter inference")
    kwargs = geometry_filter_kwargs_from_paths(
        candidates_df,
        cell_regions_csv=inputs.cell_regions_csv,
        bud_regions_csv=inputs.bud_regions_csv,
        crop_run_root=crop_run_root,
        crop_detail=inputs.crop_detail,
        daughter_inference=daughter_inference or DEFAULT_DAUGHTER_INFERENCE,
    )
    return kwargs["geometry_context"]


@dataclass(frozen=True)
class LineageContext:
    daughter_lookup: dict[tuple[str, int], int]
    event_meta: pd.DataFrame
    movie_t_end: dict[str, int]
    manual_mother_lookup: dict[tuple[str, int], int]


def _movie_t_end_map(
    event_meta: pd.DataFrame,
    cell_regions_csv: Path | str | None,
) -> dict[str, int]:
    ends: dict[str, int] = {}
    for movie, grp in event_meta.groupby(event_meta["movie"].astype(str)):
        ends[str(movie)] = int(grp["t_birth"].max())
    if cell_regions_csv is None or not Path(cell_regions_csv).is_file():
        return ends
    cells = pd.read_csv(cell_regions_csv, usecols=["movie", "frame"], low_memory=False)
    cells["movie"] = cells["movie"].astype(str)
    for movie, grp in cells.groupby("movie"):
        t_cells = int(pd.to_numeric(grp["frame"], errors="coerce").max())
        ends[str(movie)] = max(ends.get(str(movie), 0), t_cells)
    return ends


def build_lineage_context(
    *,
    candidates_csv: Path,
    geometry_inputs: "ConditionInputs",
    crop_run_root: Path | str | None = None,
    daughter_inference: str | None = None,
) -> LineageContext:
    candidates_df = pd.read_csv(candidates_csv, low_memory=False)
    ctx = build_geometry_context_for_inputs(
        candidates_df,
        geometry_inputs,
        crop_run_root=crop_run_root,
        daughter_inference=daughter_inference,
    )
    event_meta = _event_meta(candidates_df)
    return LineageContext(
        daughter_lookup=_daughter_lookup(ctx.daughter_by_event),
        event_meta=event_meta,
        movie_t_end=_movie_t_end_map(event_meta, geometry_inputs.cell_regions_csv),
        manual_mother_lookup=_manual_mother_lookup(candidates_df),
    )


def _manual_events_for_movie(
    event_meta: pd.DataFrame,
    movie: str,
) -> pd.DataFrame:
    sub = event_meta.loc[event_meta["movie"].astype(str) == str(movie)]
    if "event_has_manual" not in sub.columns:
        return sub.iloc[0:0]
    return sub.loc[sub["event_has_manual"].astype(int) == 1]


def _write_one_movie_tree(
    *,
    figures_dir: Path,
    movie: str,
    assign: pd.DataFrame,
    tree_kind: str,
    crop_detail: str,
    track_version: str,
    model_label: str,
    model_family: str,
    frame_interval_min: float,
    dpi: int,
    t_end: int,
    n_events_drawn: int,
    n_events_reference: int,
    reference_label: str,
) -> str:
    suffix = "" if tree_kind == "inference" else "_manual"
    out_png = figures_dir / f"lineage_tree_{movie}{suffix}.png"
    plot_lineage_tree(
        assign,
        out_png,
        movie=movie,
        crop_detail=crop_detail,
        track_version=track_version,
        model_label=model_label,
        tree_kind=tree_kind,
        frame_interval_min=frame_interval_min,
        dpi=dpi,
        t_end=t_end,
        n_events_drawn=n_events_drawn,
        n_events_reference=n_events_reference,
        reference_label=reference_label,
    )
    assign.to_csv(figures_dir / f"lineage_assignments_{movie}{suffix}.csv", index=False)
    summary = {
        "movie": movie,
        "model_family": model_family,
        "tree_kind": tree_kind,
        "n_events_reference": n_events_reference,
        "n_events_drawn": n_events_drawn,
        "n_with_daughter": int(assign["daughter_cell_id"].notna().sum()),
    }
    pd.DataFrame([summary]).to_csv(
        figures_dir / f"lineage_tree_{movie}{suffix}_summary.csv", index=False
    )
    return str(out_png)


def write_model_lineage_tree_figures(
    *,
    figures_dir: Path,
    candidate_pred: pd.DataFrame,
    lineage_context: LineageContext,
    crop_detail: str,
    track_version: str,
    model_family: str,
    model_label: str,
    movies: Sequence[str],
    frame_interval_min: float,
    dpi: int,
) -> list[str]:
    """Write per-movie inference + manual-labelled lineage trees under ``figures_dir``."""
    figures_dir = Path(figures_dir)
    daughter_lookup = lineage_context.daughter_lookup
    event_meta = lineage_context.event_meta
    inference_mother_lookup = _inference_mother_lookup(candidate_pred)
    manual_mother_lookup = lineage_context.manual_mother_lookup

    written: list[str] = []
    for movie in sorted(movies):
        movie = str(movie)
        movie_events = event_meta.loc[event_meta["movie"].astype(str) == movie]
        n_events_detected = int(len(movie_events))
        if n_events_detected == 0:
            continue

        t_end = lineage_context.movie_t_end.get(movie)
        if t_end is None and not movie_events.empty:
            t_end = int(movie_events["t_birth"].max())

        infer_assign = build_lineage_assignments(
            movie=movie,
            event_meta=event_meta,
            mother_by_event=inference_mother_lookup,
            daughter_lookup=daughter_lookup,
        )
        if not infer_assign.empty:
            written.append(
                _write_one_movie_tree(
                    figures_dir=figures_dir,
                    movie=movie,
                    assign=infer_assign,
                    tree_kind="inference",
                    crop_detail=crop_detail,
                    track_version=track_version,
                    model_label=model_label,
                    model_family=model_family,
                    frame_interval_min=frame_interval_min,
                    dpi=dpi,
                    t_end=int(t_end),
                    n_events_drawn=int(len(infer_assign)),
                    n_events_reference=n_events_detected,
                    reference_label="detected",
                )
            )

        manual_events = _manual_events_for_movie(event_meta, movie)
        n_events_manual = int(len(manual_events))
        if n_events_manual == 0:
            continue

        manual_assign = build_lineage_assignments(
            movie=movie,
            event_meta=event_meta,
            mother_by_event=manual_mother_lookup,
            daughter_lookup=daughter_lookup,
        )
        if manual_assign.empty:
            continue

        written.append(
            _write_one_movie_tree(
                figures_dir=figures_dir,
                movie=movie,
                assign=manual_assign,
                tree_kind="manual",
                crop_detail=crop_detail,
                track_version=track_version,
                model_label=model_label,
                model_family=model_family,
                frame_interval_min=frame_interval_min,
                dpi=dpi,
                t_end=int(t_end),
                n_events_drawn=int(len(manual_assign)),
                n_events_reference=n_events_manual,
                reference_label="manual-labelled",
            )
        )
    return written


def model_lineage_figure_paths(model_dir: Path, movies: Sequence[str]) -> list[str]:
    figures_dir = Path(model_dir) / "figures"
    paths: list[str] = []
    for movie in movies:
        for suffix in ("", "_manual"):
            path = figures_dir / f"lineage_tree_{movie}{suffix}.png"
            if path.is_file():
                paths.append(str(path))
    return paths
