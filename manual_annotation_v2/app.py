"""CLI for the manual-only annotation application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .export import export_early_manual_buds, export_mother_centroid_annotations
from .mock import create_demo_store
from .store import AnnotationStore


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m manual_annotation_v2",
        description=(
            "Manual-only budding GT annotation (events → mothers → ROI windows → flags). "
            "No TAP/detections/ranking. Does not replace scripts/imagej/."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Create mock movie + empty project and open UI")
    demo.add_argument("--out", type=Path, default=Path("manual_annotation_v2_demo"))
    demo.add_argument("--no-show", action="store_true")

    launch = sub.add_parser("launch", help="Open or create a project for a movie TIFF")
    launch.add_argument("--movie", type=Path, required=True)
    launch.add_argument("--project", type=Path, required=True, help="Project directory")
    launch.add_argument("--channel", type=int, default=0)
    launch.add_argument("--no-show", action="store_true")

    export = sub.add_parser("export", help="Export Fiji-like CSV summaries from a project")
    export.add_argument("--project", type=Path, required=True)
    export.add_argument("--early-buds", type=Path, default=None)
    export.add_argument("--mother-centroids", type=Path, default=None)

    return p


def _run(store: AnnotationStore, *, show: bool) -> int:
    print(f"Project:  {store.root}")
    print(f"Movie:    {store.movie_path}  (T={store.n_frames})")
    print(f"Stage:    {store.stage.value}")
    print(f"Events:   {len(store.active_events())}")
    print("Manual only — no model inputs loaded.")
    if not show:
        # Avoid Qt viewer construction in headless smoke (offscreen teardown can SIGSEGV).
        store.save()
        return 0

    from .viewer import create_viewer

    viewer = create_viewer(store, show=True)
    print(viewer._manual_v2_controller.status_text())
    import napari

    napari.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "demo":
        store = create_demo_store(args.out)
        return _run(store, show=not args.no_show)

    if args.command == "launch":
        project = Path(args.project)
        if (project / "project.json").exists():
            store = AnnotationStore.open(project, channel_index=args.channel)
        else:
            store = AnnotationStore.create(
                project, args.movie, channel_index=args.channel
            )
        return _run(store, show=not args.no_show)

    if args.command == "export":
        store = AnnotationStore.open(args.project)
        early = args.early_buds or (store.root / "early_manual_buds.csv")
        mother = args.mother_centroids or (store.root / "mother_centroid_annotations.csv")
        export_early_manual_buds(store, early)
        export_mother_centroid_annotations(store, mother)
        print(f"Wrote {early}")
        print(f"Wrote {mother}")
        print(
            "Note: v2 mother/bud windows are [t-3..t+3] / [t..t+3]; "
            "Fiji propagate uses [t-3..t+5]."
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
