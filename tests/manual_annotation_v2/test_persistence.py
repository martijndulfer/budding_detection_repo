"""Atomic save / crash recovery tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from manual_annotation_v2.geometry import EllipseRoi
from manual_annotation_v2.mock import create_demo_store
from manual_annotation_v2.store import AnnotationStore


def test_interrupted_save_prefers_complete_tmp(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo")
    store.add_event(t_birth=5, bud_roi=EllipseRoi.from_center(10, 10))
    root = store.root

    # Simulate: new snapshot fully written to .save_tmp, live files moved to bak,
    # promote not finished.
    tmp = root / ".save_tmp"
    bak = root / ".save_bak"
    if tmp.exists():
        shutil.rmtree(tmp)
    if bak.exists():
        shutil.rmtree(bak)
    tmp.mkdir()
    bak.mkdir()
    for name in ("project.json", "events.csv", "rois.csv", "frame_review.csv"):
        shutil.move(str(root / name), str(bak / name))

    # Write a *new* complete state into tmp (event count 2 marker via notes).
    meta = json.loads((bak / "project.json").read_text())
    meta["annotator_id"] = "recovered-tmp"
    (tmp / "project.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name in ("events.csv", "rois.csv", "frame_review.csv"):
        shutil.copy2(bak / name, tmp / name)

    again = AnnotationStore.open(root)
    assert again.annotator_id == "recovered-tmp"
    assert not (root / ".save_tmp").exists()
    assert not (root / ".save_bak").exists()


def test_interrupted_save_falls_back_to_bak(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo2")
    store.add_event(t_birth=7, bud_roi=EllipseRoi.from_center(11, 12))
    root = store.root
    bak = root / ".save_bak"
    if bak.exists():
        shutil.rmtree(bak)
    bak.mkdir()
    for name in ("project.json", "events.csv", "rois.csv", "frame_review.csv"):
        shutil.copy2(root / name, bak / name)
    # Destroy live project.json (as if promote failed after clearing live files)
    (root / "project.json").unlink()
    again = AnnotationStore.open(root)
    assert len(again.active_events()) == 1
    assert int(again.active_events().iloc[0]["t_birth"]) == 7


def test_atomic_save_leaves_consistent_files(tmp_path: Path) -> None:
    store = create_demo_store(tmp_path / "demo3")
    store.add_event(t_birth=3, bud_roi=EllipseRoi.from_center(1, 1))
    assert (store.root / "project.json").exists()
    assert (store.root / "events.csv").exists()
    assert (store.root / "rois.csv").exists()
    assert (store.root / "frame_review.csv").exists()
    assert not (store.root / ".save_tmp").exists()
