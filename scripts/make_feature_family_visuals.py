#!/usr/bin/env python3
"""Generate presentation-ready visuals for interpretable feature families."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _path in (_REPO_ROOT, _REPO_ROOT / "pipeline" / "lineages"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from mother_assignment.models.data import apply_candidate_filter, events_with_manual_present  # noqa: E402

from feature_family_visual_utils import (  # noqa: E402
    DEFAULT_MAX_DEFORM_LOCAL_BIRTH,
    FAMILY_NAMES,
    SelectionResult,
    auto_select_for_family,
    auto_select_gt_mother_for_family,
    build_movie_cfg,
    load_movie_context,
    manifest_row,
    merge_anchor_labels,
    render_candidate_deformation_triptych,
    render_derivative_coupling_overlay,
    render_contact_geometry_triptych,
    render_image_neck_overlay,
    render_motion_visuals,
    render_mother_plausibility_composite,
    merge_pinned_and_auto_gt_selections,
    pinned_gt_mother_examples_for_family,
    resolve_movie_artifact_paths,
    safe_float,
    select_gt_mother_examples_for_family,
    selection_from_pinned_example,
    write_caption,
    write_selection_summary,
    _example_slug,
)

logger = logging.getLogger(__name__)

DEFAULT_EVAL = (
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240/crop_otsu/eval_mov1"
)
DEFAULT_RAW_MOVIE = "/scratch/p324228/data/yeast/mov1.tif"
DEFAULT_OUT = "results/presentation_feature_family_visuals"
DEFAULT_BUILT_FEATURES_CSV = Path(
    "/scratch/p324228/runtime_data/yeast/thesis_results/experiment_30039765/"
    "inputs/built_features/crop_percentile/unmerged/features/candidates_labelled.csv"
)
DEFAULT_CROP_RUN_ROOT = Path(
    "/scratch/p324228/runtime_data/yeast/crop_detail_threshold/run_29497240"
)
DEFAULT_CROP_DETAIL = "crop_percentile"
DEFAULT_CELL_REGIONS_CSV = (
    DEFAULT_CROP_RUN_ROOT / DEFAULT_CROP_DETAIL / "features" / "cell_regions_all.csv"
)
DEFAULT_RAW_MOVIE_DIR = Path("/scratch/p324228/data/yeast")
DEFAULT_MOVIES = [f"mov{i}" for i in range(1, 7)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one presentation visual per interpretable feature family.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--movie", default=None, help="Restrict to one movie (default: all mov1--mov6 for --gt-mother)")
    parser.add_argument(
        "--movies",
        nargs="*",
        default=None,
        help="Explicit movie list for pooled GT-mother selection (overrides --movie)",
    )
    parser.add_argument("--event-id", type=int, default=None, help="Budding event id (explicit mode)")
    parser.add_argument("--candidate-cell-id", type=int, default=None, help="Focal candidate cell id (explicit mode)")
    parser.add_argument("--auto-select", action="store_true", help="Pick one representative example per family")
    parser.add_argument(
        "--gt-mother",
        action="store_true",
        help="Pick GT-mother examples where the family score top-ranks among event candidates",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Anchor-labelled candidates CSV (required for --gt-mother when features lack is_manual_mother)",
    )
    parser.add_argument(
        "--no-gt-require-top-rank",
        action="store_true",
        help="Allow GT-mother picks even when a competitor scores higher on the family metric",
    )
    parser.add_argument(
        "--examples-per-family",
        type=int,
        default=1,
        help="Number of GT-mother examples per family (ranked by in-event feature margin)",
    )
    parser.add_argument(
        "--max-deform-local-birth",
        type=float,
        default=DEFAULT_MAX_DEFORM_LOCAL_BIRTH,
        help=(
            "Skip non-deformation families when any shortlist candidate exceeds this "
            "deform_local_birth value (use a negative value to disable)"
        ),
    )
    parser.add_argument(
        "--min-gt-margin",
        type=float,
        default=0.03,
        help="Minimum GT-minus-runner-up margin on the primary feature (GT mode)",
    )
    parser.add_argument(
        "--min-contenders",
        type=int,
        default=2,
        help="Require at least this many fair-shortlist candidates per event (GT mode)",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(FAMILY_NAMES),
        choices=list(FAMILY_NAMES),
        help="Feature families to render",
    )
    parser.add_argument("--raw-movie", type=Path, default=None, help="Single raw movie TIF (explicit/auto mode)")
    parser.add_argument(
        "--raw-movie-dir",
        type=Path,
        default=DEFAULT_RAW_MOVIE_DIR,
        help="Directory containing movN.tif files (GT-mother multi-movie mode)",
    )
    parser.add_argument("--bud-regions-csv", type=Path, default=None)
    parser.add_argument("--bud-masks-npz", type=Path, default=None)
    parser.add_argument("--cell-regions-csv", type=Path, default=None)
    parser.add_argument("--cell-masks-npz", type=Path, default=None)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Candidate feature table (default: thesis crop_otsu/unmerged built_features)",
    )
    parser.add_argument(
        "--candidate-filter",
        default="fair_adult_disk_pm1",
        help="Shortlist filter applied before example selection (default: fair_adult_disk_pm1)",
    )
    parser.add_argument(
        "--crop-run-root",
        type=Path,
        default=DEFAULT_CROP_RUN_ROOT,
        help="Crop-detail eval root for fair_adult_disk_pm1 bud geometry",
    )
    parser.add_argument(
        "--crop-detail",
        default=DEFAULT_CROP_DETAIL,
        help="Crop-detail subdirectory under --crop-run-root",
    )
    parser.add_argument("--eval-dir", type=Path, default=Path(DEFAULT_EVAL), help="Used to fill missing artifact paths")
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--channel-index", type=int, default=0, help="Brightfield channel in raw movie")
    parser.add_argument("--pad-before", type=int, default=3, help="Frames before birth in motion GIF")
    parser.add_argument("--pad-after", type=int, default=5, help="Frames after birth in motion GIF")
    parser.add_argument("--crop-pad", type=int, default=28, help="Pixel padding around event crop")
    parser.add_argument("--gif-fps", type=int, default=4)
    return parser.parse_args(argv)


def _filter_kwargs_for_candidate_filter(args: argparse.Namespace) -> dict[str, object]:
    from mother_assignment.models.candidate_geometry_filter import requires_geometry_filter

    candidate_filter = str(args.candidate_filter)
    if not requires_geometry_filter(candidate_filter):
        return {}
    cell_regions_csv = args.cell_regions_csv or DEFAULT_CELL_REGIONS_CSV
    if not Path(cell_regions_csv).is_file():
        raise FileNotFoundError(
            f"Filter {candidate_filter!r} requires cell regions CSV (missing: {cell_regions_csv})"
        )
    return {
        "cell_regions_csv": Path(cell_regions_csv),
        "crop_run_root": Path(args.crop_run_root),
        "crop_detail": str(args.crop_detail),
    }


def load_candidates(args: argparse.Namespace) -> pd.DataFrame:
    candidates_path = args.candidates or DEFAULT_BUILT_FEATURES_CSV
    if not Path(candidates_path).is_file():
        raise FileNotFoundError(f"Missing candidates table: {candidates_path}")
    candidates = pd.read_csv(candidates_path, low_memory=False)
    if args.labels_csv is not None:
        candidates = merge_anchor_labels(candidates, args.labels_csv)
    movies = _movies_for_selection(args)
    if movies:
        movie_set = {str(m) for m in movies}
        candidates = candidates.loc[candidates["movie"].astype(str).isin(movie_set)].copy()
    filter_kwargs = _filter_kwargs_for_candidate_filter(args)
    candidates = events_with_manual_present(
        apply_candidate_filter(candidates, str(args.candidate_filter), **filter_kwargs)
    )
    if candidates.empty:
        raise ValueError(
            f"No candidate rows after filter {args.candidate_filter!r} for movies={movies!r}."
        )
    return candidates


def _movies_for_selection(args: argparse.Namespace) -> list[str] | None:
    if args.movies:
        return [str(m) for m in args.movies]
    if args.movie is not None:
        return [str(args.movie)]
    if args.gt_mother:
        return list(DEFAULT_MOVIES)
    return None


def _selection_movie(args: argparse.Namespace) -> str | None:
    if args.movies or args.gt_mother and args.movie is None:
        return None
    return str(args.movie or "mov1")


def build_movie_cfg_for_selection(
    selection: SelectionResult,
    args: argparse.Namespace,
    paths: dict[str, Path],
) -> dict[str, str]:
    movie_paths = resolve_movie_artifact_paths(
        movie=str(selection.movie),
        crop_run_root=Path(args.crop_run_root),
        crop_detail=str(args.crop_detail),
        raw_movie_dir=Path(args.raw_movie_dir),
    )
    for name, path in movie_paths.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing {name} for {selection.movie}: {path}")
    return build_movie_cfg(
        bud_regions_csv=movie_paths["bud_regions_csv"],
        bud_masks_npz=movie_paths["bud_masks_npz"],
        cell_regions_csv=movie_paths["cell_regions_csv"],
        cell_masks_npz=movie_paths["cell_masks_npz"],
        raw_movie=movie_paths["raw_movie"],
    )


def resolve_artifact_paths(args: argparse.Namespace) -> dict[str, Path]:
    eval_dir = Path(args.eval_dir)
    raw_movie = args.raw_movie or Path(DEFAULT_RAW_MOVIE)
    return {
        "bud_regions_csv": args.bud_regions_csv or eval_dir / "annotations" / "regions.csv",
        "bud_masks_npz": args.bud_masks_npz or eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        "cell_regions_csv": args.cell_regions_csv or eval_dir / "segmentation" / "regions.csv",
        "cell_masks_npz": args.cell_masks_npz or eval_dir / "segmentation" / "cell_detection_masks.npz",
        "raw_movie": raw_movie,
    }


def _candidate_row(
    candidates: pd.DataFrame,
    movie: str,
    event_id: int,
    candidate_cell_id: int,
) -> pd.Series | None:
    mask = (
        (candidates["movie"].astype(str) == str(movie))
        & (candidates["event_id"].astype(int) == int(event_id))
        & (candidates["candidate_cell_id"].astype(int) == int(candidate_cell_id))
    )
    rows = candidates.loc[mask]
    if rows.empty:
        return None
    return rows.iloc[0]


def _event_candidates(candidates: pd.DataFrame, movie: str, event_id: int) -> pd.DataFrame:
    mask = (candidates["movie"].astype(str) == str(movie)) & (candidates["event_id"].astype(int) == int(event_id))
    out = candidates.loc[mask].copy()
    if "candidate_generation_rank" in out.columns:
        out = out.sort_values("candidate_generation_rank", ascending=True, na_position="last")
    return out


def _selection_from_explicit(
    family: str,
    movie: str,
    event_id: int,
    candidate_cell_id: int,
    row: pd.Series,
) -> SelectionResult:
    keys = {
        "contact_geometry": ("contact_support", "early_band_overlap_mean"),
        "motion": ("motion_validity", "relative_outward_motion_support"),
        "mother_plausibility": ("mother_age_norm", "candidate_area_plausibility"),
        "image_neck": ("neck_corridor_cost_mean", "line_of_sight_clear_fraction"),
        "candidate_deformation": ("deform_local_birth", "shape_major_axis_bud_alignment_birth"),
        "derivative_coupling": ("deriv_path_cost_early", "deriv_axis_derivative_alignment_early"),
    }
    k1, k2 = keys.get(family, ("", ""))
    return SelectionResult(
        family=family,
        movie=movie,
        event_id=int(event_id),
        candidate_cell_id=int(candidate_cell_id),
        t_birth=int(row.get("t_birth", 0)),
        selection_mode="explicit",
        key_feature_1=k1,
        key_feature_2=k2,
        key_value_1=safe_float(row.get(k1)),
        key_value_2=safe_float(row.get(k2)),
        notes=f"Explicit selection for {family}.",
    )


def render_family(
    family: str,
    *,
    selection: SelectionResult,
    movie_cfg: dict[str, str],
    candidates: pd.DataFrame,
    out_root: Path,
    channel_index: int,
    crop_pad: int,
    pad_before: int,
    pad_after: int,
    gif_fps: int,
) -> list[dict]:
    row = _candidate_row(
        candidates,
        selection.movie,
        selection.event_id,
        selection.candidate_cell_id,
    )
    if row is None:
        raise RuntimeError(
            f"No candidate row for {selection.movie} event={selection.event_id} "
            f"candidate={selection.candidate_cell_id}"
        )
    event_cands = _event_candidates(candidates, selection.movie, selection.event_id)
    ctx = load_movie_context(
        movie=selection.movie,
        event_id=selection.event_id,
        candidate_cell_id=selection.candidate_cell_id,
        movie_cfg=movie_cfg,
        channel_index=channel_index,
        crop_pad=crop_pad,
        candidate_row=row.to_dict(),
        event_candidates=event_cands,
    )
    family_dir = out_root / family
    family_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []
    slug = _example_slug(selection)

    if family == "contact_geometry":
        out_path = family_dir / f"{slug}_contact_geometry_triptych.png"
        render_contact_geometry_triptych(ctx, out_path)
        write_caption(family_dir / f"{slug}_contact_geometry_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, out_path, selection))

    elif family == "motion":
        gif_path = family_dir / f"{slug}_motion.gif"
        triptych_path = family_dir / f"{slug}_motion_triptych.png"
        render_motion_visuals(
            ctx,
            gif_path,
            triptych_path,
            pad_before=pad_before,
            pad_after=pad_after,
            fps=gif_fps,
        )
        write_caption(family_dir / f"{slug}_motion_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, gif_path, selection, notes="motion GIF"))
        manifest_rows.append(manifest_row(family, triptych_path, selection, notes="motion triptych"))

    elif family == "mother_plausibility":
        out_path = family_dir / f"{slug}_mother_plausibility_composite.png"
        render_mother_plausibility_composite(ctx, out_path)
        write_caption(family_dir / f"{slug}_mother_plausibility_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, out_path, selection))

    elif family == "image_neck":
        out_path = family_dir / f"{slug}_image_neck_overlay.png"
        render_image_neck_overlay(ctx, out_path)
        write_caption(family_dir / f"{slug}_image_neck_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, out_path, selection))

    elif family == "candidate_deformation":
        out_path = family_dir / f"{slug}_candidate_deformation_triptych.png"
        render_candidate_deformation_triptych(ctx, out_path)
        write_caption(family_dir / f"{slug}_candidate_deformation_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, out_path, selection))

    elif family == "derivative_coupling":
        out_path = family_dir / f"{slug}_derivative_coupling_overlay.png"
        metrics = render_derivative_coupling_overlay(ctx, out_path)
        if isinstance(ctx.candidate_row, dict):
            ctx.candidate_row.update(metrics)
        write_caption(family_dir / f"{slug}_derivative_coupling_caption.txt", family=family, ctx=ctx, selection=selection)
        manifest_rows.append(manifest_row(family, out_path, selection))

    else:
        raise ValueError(f"Unknown family: {family}")

    return manifest_rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.auto_select and not args.gt_mother:
        if args.event_id is None or args.candidate_cell_id is None:
            logger.error(
                "Explicit mode requires --event-id and --candidate-cell-id "
                "(or use --auto-select / --gt-mother)."
            )
            return 2
    if args.auto_select and args.gt_mother:
        logger.error("Use only one of --auto-select or --gt-mother.")
        return 2
    paths = resolve_artifact_paths(args)
    if not args.gt_mother:
        for name, path in paths.items():
            if not Path(path).exists():
                logger.error("Missing required input: %s -> %s", name, path)
                return 1

    try:
        candidates = load_candidates(args)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    if args.gt_mother and args.labels_csv is None and "is_manual_mother" not in candidates.columns:
        logger.error(
            "--gt-mother requires --labels-csv when candidates lack is_manual_mother "
            "(e.g. raw interpretable_candidates.csv)."
        )
        return 2
    movie_cfg = build_movie_cfg(
        bud_regions_csv=paths["bud_regions_csv"],
        bud_masks_npz=paths["bud_masks_npz"],
        cell_regions_csv=paths["cell_regions_csv"],
        cell_masks_npz=paths["cell_masks_npz"],
        raw_movie=paths["raw_movie"],
    )
    max_deform = float(args.max_deform_local_birth)
    if max_deform < 0:
        max_deform_value: float | None = None
    else:
        max_deform_value = max_deform
    selection_movie = _selection_movie(args)
    out_root = Path(args.out)
    if args.gt_mother:
        out_root = out_root / "gt_mother"
    out_root.mkdir(parents=True, exist_ok=True)

    selections: list[SelectionResult] = []
    all_manifest_rows: list[dict] = []

    for family in args.families:
        family_selections: list[SelectionResult] = []
        if args.gt_mother:
            auto_min_runner_up = 0.05 if family in {"mother_plausibility", "derivative_coupling"} else 0.0
            auto_selections = select_gt_mother_examples_for_family(
                candidates,
                family,
                movie=selection_movie,
                n_examples=max(int(args.examples_per_family) * 3, int(args.examples_per_family)),
                min_margin=float(args.min_gt_margin),
                min_contenders=int(args.min_contenders),
                require_top_rank=not args.no_gt_require_top_rank,
                max_deform_local_birth=max_deform_value,
                min_runner_up=auto_min_runner_up,
            )
            family_selections = merge_pinned_and_auto_gt_selections(
                family,
                candidates,
                n_examples=int(args.examples_per_family),
                auto_selections=auto_selections,
                min_margin=float(args.min_gt_margin),
                min_contenders=int(args.min_contenders),
                require_top_rank=not args.no_gt_require_top_rank,
                max_deform_local_birth=max_deform_value,
                min_runner_up=auto_min_runner_up,
            )
            # Always refresh pinned thesis panels even when not in the auto top-N.
            pinned_keys = {(s.movie, s.event_id, s.candidate_cell_id) for s in family_selections}
            for pin in pinned_gt_mother_examples_for_family(family):
                pinned_sel = selection_from_pinned_example(candidates, family, pin)
                if pinned_sel is None:
                    continue
                key = (pinned_sel.movie, pinned_sel.event_id, pinned_sel.candidate_cell_id)
                if key not in pinned_keys:
                    family_selections.append(pinned_sel)
                    pinned_keys.add(key)
            if not family_selections:
                logger.warning("Could not select GT-mother examples for family=%s; skipping.", family)
                continue
        elif args.auto_select:
            selection = auto_select_for_family(candidates, family, movie=selection_movie)
            if selection is None:
                logger.warning("Could not auto-select example for family=%s; skipping.", family)
                continue
            family_selections = [selection]
        else:
            row = _candidate_row(candidates, args.movie or "mov1", args.event_id, args.candidate_cell_id)
            if row is None:
                logger.error(
                    "No candidate row for movie=%s event=%s candidate=%s",
                    args.movie or "mov1",
                    args.event_id,
                    args.candidate_cell_id,
                )
                return 1
            family_selections = [
                _selection_from_explicit(
                    family,
                    str(args.movie or "mov1"),
                    int(args.event_id),
                    int(args.candidate_cell_id),
                    row,
                )
            ]

        for selection in family_selections:
            selections.append(selection)
            logger.info(
                "Rendering %s: movie=%s event=%s candidate=%s mode=%s margin=%.4f ex=%d",
                family,
                selection.movie,
                selection.event_id,
                selection.candidate_cell_id,
                selection.selection_mode,
                safe_float(selection.feature_margin, 0.0),
                selection.example_index,
            )
            try:
                render_cfg = (
                    build_movie_cfg_for_selection(selection, args, paths)
                    if args.gt_mother
                    else movie_cfg
                )
                rows = render_family(
                    family,
                    selection=selection,
                    movie_cfg=render_cfg,
                    candidates=candidates,
                    out_root=out_root,
                    channel_index=int(args.channel_index),
                    crop_pad=int(args.crop_pad),
                    pad_before=int(args.pad_before),
                    pad_after=int(args.pad_after),
                    gif_fps=int(args.gif_fps),
                )
                all_manifest_rows.extend(rows)
            except Exception as exc:
                logger.exception("Failed to render family=%s: %s", family, exc)
                return 1

    if all_manifest_rows:
        pd.DataFrame(all_manifest_rows).to_csv(out_root / "manifest.csv", index=False)
    write_selection_summary(out_root / "selection_summary.json", selections)
    logger.info("Wrote outputs to %s", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
