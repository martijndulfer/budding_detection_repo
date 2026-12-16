"""CLI entry point for the Napari manual annotation prototype."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .io import export_early_manual_buds, export_mother_centroid_annotations
from .project import create_demo_project, load_project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m manual_annotation",
        description=(
            "Napari prototype for manual budding annotation "
            "(alternative frontend; does not replace scripts/imagej/)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Create mock data and launch the viewer.")
    demo.add_argument(
        "--out",
        type=Path,
        default=Path("manual_annotation_demo"),
        help="Directory for mock movie/CSV (default: ./manual_annotation_demo)",
    )
    demo.add_argument(
        "--no-show",
        action="store_true",
        help="Build the viewer without entering the Qt event loop (smoke).",
    )

    launch = sub.add_parser("launch", help="Annotate a real movie + candidate CSV.")
    launch.add_argument("--movie", type=Path, required=True, help="TIFF movie path")
    launch.add_argument(
        "--events",
        type=Path,
        required=True,
        help="Candidate events CSV (early_manual_buds.csv or mock schema)",
    )
    launch.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Session autosave CSV (default: <movie_stem>_manual_annotation_session.csv)",
    )
    launch.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel index for TCYX movies (default: 0)",
    )
    launch.add_argument(
        "--no-show",
        action="store_true",
        help="Build the viewer without entering the Qt event loop (smoke).",
    )

    export = sub.add_parser(
        "export",
        help="Convert a session CSV to Fiji-compatible early buds / mother tables.",
    )
    export.add_argument("--session", type=Path, required=True)
    export.add_argument(
        "--early-buds",
        type=Path,
        default=None,
        help="Output early_manual_buds.csv path",
    )
    export.add_argument(
        "--mother-centroids",
        type=Path,
        default=None,
        help="Output mother_centroid_annotations.csv path",
    )

    return parser


def _run_viewer(project, *, show: bool) -> int:
    from .viewer import create_viewer

    viewer = create_viewer(project, show=show)
    controller = viewer._manual_annotation_controller
    print(f"Movie:     {project.movie_path}")
    print(f"Events:    {project.events_path} ({project.session.n_events} candidates)")
    print(f"Session:   {project.session_path}")
    print(f"Shortcuts: Y/N/U budding, M mother pick, ←/→ events, Enter save+next")
    print(f"Status:    {controller.session.summary()}")
    if show:
        import napari

        napari.run()
    else:
        # Headless smoke: touch current event and close.
        controller.refresh_current_event()
        viewer.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        project = create_demo_project(args.out)
        return _run_viewer(project, show=not args.no_show)

    if args.command == "launch":
        project = load_project(
            movie=args.movie,
            events=args.events,
            session=args.session,
            channel_index=args.channel,
        )
        return _run_viewer(project, show=not args.no_show)

    if args.command == "export":
        import pandas as pd

        from .schemas import ensure_session_columns

        session = ensure_session_columns(pd.read_csv(args.session))
        wrote = []
        if args.early_buds is not None:
            export_early_manual_buds(session, args.early_buds)
            wrote.append(str(args.early_buds))
        if args.mother_centroids is not None:
            export_mother_centroid_annotations(session, args.mother_centroids)
            wrote.append(str(args.mother_centroids))
        if not wrote:
            # Default: write both next to the session file.
            base = args.session.parent
            early = base / "early_manual_buds.csv"
            mother = base / "mother_centroid_annotations.csv"
            export_early_manual_buds(session, early)
            export_mother_centroid_annotations(session, mother)
            wrote = [str(early), str(mother)]
        print("Wrote:")
        for path in wrote:
            print(f"  {path}")
        return 0

    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
