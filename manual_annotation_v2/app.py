"""CLI / entry point for manual annotation v2.1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .export import (
    export_bud_like_exclusions,
    export_early_manual_buds,
    export_frame_review,
    export_manual_events,
    export_manual_rois,
    export_mother_centroid_annotations,
    export_propagated_long,
    export_summary,
    validate_project,
)
from .mock import create_demo_store
from .schemas import ProjectMode
from .store import AnnotationStore


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m manual_annotation_v2",
        description=(
            "Manual-only budding GT annotation. No TAP/detections/ranking. "
            "Does not replace scripts/imagej/."
        ),
    )
    sub = p.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Create/reopen mock demo project and open UI")
    demo.add_argument("--out", type=Path, default=Path("manual_annotation_v2_demo"))
    demo.add_argument("--reset", action="store_true", help="Wipe and recreate demo project")
    demo.add_argument("--no-show", action="store_true")

    launch = sub.add_parser("launch", help="Open or create a project for a movie TIFF")
    launch.add_argument("--movie", type=Path, default=None)
    launch.add_argument("--project", type=Path, required=True)
    launch.add_argument("--channel", type=int, default=0)
    launch.add_argument("--axes", type=str, default=None, help="Override axes e.g. TCYX")
    launch.add_argument(
        "--mode",
        type=str,
        default=ProjectMode.COMPLETE.value,
        choices=[m.value for m in ProjectMode],
        help="bud_only | bud_mother | complete",
    )
    launch.add_argument("--bud-radius", type=float, default=8.0)
    launch.add_argument("--no-show", action="store_true")

    export = sub.add_parser("export", help="Export tables + validation summary")
    export.add_argument("--project", type=Path, required=True)
    export.add_argument("--outdir", type=Path, default=None)
    export.add_argument("--complete-only", action="store_true")

    validate = sub.add_parser("validate", help="Validate a project without exporting")
    validate.add_argument("--project", type=Path, required=True)

    return p


def _run(store: AnnotationStore, *, show: bool) -> int:
    print(f"Project:  {store.root}")
    print(f"Movie:    {store.movie_path}  (T={store.n_frames})")
    print(f"Channel:  {store.movie_config.selected_channel}  axes={store.movie_config.resolved_axes}")
    print(f"Stage:    {store.stage.value}")
    print(f"Events:   {len(store.active_events())}")
    print("Manual only — no model inputs loaded.")
    if not show:
        store.save()
        return 0
    from .viewer import create_viewer
    import napari

    viewer = create_viewer(store, show=True)
    print(viewer._manual_v2_controller.status_text())
    napari.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Default startup menu when no subcommand (no Python coding required).
    if args.command is None:
        print(
            "Manual annotation v2.1 — independent budding ground truth\n"
            "  1) demo     Create/reopen mock demo UI\n"
            "  2) launch   Create or open a project for a movie TIFF\n"
            "  3) export   Export tables + validation\n"
            "  4) validate Validate a project\n\n"
            "Examples:\n"
            "  python -m manual_annotation_v2 demo --out ./manual_annotation_v2_demo\n"
            "  python -m manual_annotation_v2 launch --project ./proj --movie movie.tif --axes TCYX\n"
            "  python -m manual_annotation_v2 export --project ./proj\n"
            "  bash launch_manual_annotation.sh\n"
        )
        return 0

    if args.command == "demo":
        store = create_demo_store(args.out, reset=bool(args.reset))
        return _run(store, show=not args.no_show)

    if args.command == "launch":
        project = Path(args.project)
        if (project / "project.json").exists():
            store = AnnotationStore.open(project)
        else:
            if args.movie is None:
                print("--movie is required when creating a new project", file=sys.stderr)
                return 2
            store = AnnotationStore.create(
                project,
                args.movie,
                channel_index=args.channel,
                axes_override=args.axes,
                project_mode=args.mode,
                default_bud_radius=args.bud_radius,
            )
        return _run(store, show=not args.no_show)

    if args.command == "export":
        store = AnnotationStore.open(args.project)
        out = Path(args.outdir) if args.outdir else store.root / "exports"
        out.mkdir(parents=True, exist_ok=True)
        report = validate_project(store)
        print("Validation:", "OK" if report["ok"] else "ERRORS")
        for e in report["errors"]:
            print("  ERROR:", e)
        for w in report["warnings"]:
            print("  WARN:", w)
        complete = bool(args.complete_only)
        export_early_manual_buds(store, out / "early_manual_buds.csv", require_complete=complete)
        export_mother_centroid_annotations(
            store, out / "mother_centroid_annotations.csv", require_complete=complete
        )
        export_manual_events(store, out / "manual_events.csv")
        export_manual_rois(store, out / "manual_rois.csv")
        export_frame_review(store, out / "frame_review.csv")
        export_bud_like_exclusions(store, out / "manual_bud_like_exclusions.csv")
        export_propagated_long(store, out / "bud_mother_rois_propagated_long.csv")
        export_summary(store, out / "annotation_summary.json")
        print(f"Wrote exports under {out}")
        return 0 if report["ok"] or not complete else 1

    if args.command == "validate":
        store = AnnotationStore.open(args.project)
        report = validate_project(store)
        print(report)
        return 0 if report["ok"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
