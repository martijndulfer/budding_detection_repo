"""Movie axis resolution tests with pixel-encoded identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from manual_annotation_v2.movie_io import (
    extract_interleaved_channel,
    extract_tyx,
    load_movie_with_config,
    resolve_axes,
)


def _encode(t: int, c: int = 0, z: int = 0) -> float:
    return float(1000 * t + 100 * c + z)


def test_resolve_axes_rejects_qyx_placeholder() -> None:
    assert resolve_axes((40, 128, 128), "QYX") == "TYX"
    assert resolve_axes((40, 128, 128), "CYX") == "TYX"
    assert resolve_axes((214, 3, 512, 512), "TCYX") == "TCYX"
    assert resolve_axes((3, 214, 512, 512), None) == "CTYX"


def test_tyx_roundtrip(tmp_path: Path) -> None:
    arr = np.zeros((5, 8, 8), dtype=np.float32)
    for t in range(5):
        arr[t, 0, 0] = _encode(t)
    path = tmp_path / "tyx.tif"
    tifffile.imwrite(path, arr.astype(np.uint16))
    stack, cfg = load_movie_with_config(path, axes_override="TYX")
    assert cfg.resolved_axes == "TYX"
    assert stack.shape == (5, 8, 8)
    for t in range(5):
        assert float(stack[t, 0, 0]) == pytest.approx(_encode(t))


def test_tcyx_channel_selection(tmp_path: Path) -> None:
    arr = np.zeros((4, 3, 6, 6), dtype=np.float32)
    for t in range(4):
        for c in range(3):
            arr[t, c, 0, 0] = _encode(t, c)
    path = tmp_path / "tcyx.tif"
    tifffile.imwrite(path, arr.astype(np.uint16))
    stack, cfg = load_movie_with_config(path, channel_index=2, axes_override="TCYX")
    assert cfg.selected_channel == 2
    assert stack.shape[0] == 4
    for t in range(4):
        assert float(stack[t, 0, 0]) == pytest.approx(_encode(t, 2))


def test_ctyx_channel_selection(tmp_path: Path) -> None:
    arr = np.zeros((3, 4, 6, 6), dtype=np.float32)
    for c in range(3):
        for t in range(4):
            arr[c, t, 0, 0] = _encode(t, c)
    path = tmp_path / "ctyx.tif"
    tifffile.imwrite(path, arr.astype(np.uint16))
    stack, cfg = load_movie_with_config(path, channel_index=1, axes_override="CTYX")
    for t in range(4):
        assert float(stack[t, 0, 0]) == pytest.approx(_encode(t, 1))
    assert cfg.resolved_axes == "CTYX"


def test_tyxc_channel_selection(tmp_path: Path) -> None:
    arr = np.zeros((4, 6, 6, 2), dtype=np.float32)
    for t in range(4):
        for c in range(2):
            arr[t, 0, 0, c] = _encode(t, c)
    out = extract_tyx(arr, "TYXC", channel_index=1)
    for t in range(4):
        assert float(out[t, 0, 0]) == pytest.approx(_encode(t, 1))


def test_tzyx_and_tczyx() -> None:
    tzyx = np.zeros((3, 2, 4, 4), dtype=np.float32)
    for t in range(3):
        for z in range(2):
            tzyx[t, z, 0, 0] = _encode(t, 0, z)
    assert float(extract_tyx(tzyx, "TZYX", z_index=1)[2, 0, 0]) == pytest.approx(
        _encode(2, 0, 1)
    )
    tczyx = np.zeros((3, 2, 2, 4, 4), dtype=np.float32)
    for t in range(3):
        for c in range(2):
            for z in range(2):
                tczyx[t, c, z, 0, 0] = _encode(t, c, z)
    out = extract_tyx(tczyx, "TCZYX", channel_index=1, z_index=0)
    assert float(out[1, 0, 0]) == pytest.approx(_encode(1, 1, 0))


def test_interleaved_incomplete_requires_available_pages() -> None:
    # Simulate TC interleaving where the final brightfield page is missing:
    # frames 0..3 complete (16 pages), frame 4 channel 0 absent.
    n_frames, n_ch = 5, 4
    n_pages = n_frames * n_ch - n_ch  # drop entire last timepoint's pages
    pages = np.zeros((n_pages, 3, 3), dtype=np.float32)
    for t in range(n_frames):
        for c in range(n_ch):
            idx = t * n_ch + c
            if idx >= n_pages:
                break
            pages[idx, 0, 0] = _encode(t, c)
    with pytest.raises(ValueError, match="Missing page"):
        extract_interleaved_channel(
            pages, n_channels=n_ch, channel_index=0, n_frames=n_frames
        )
    out = extract_interleaved_channel(
        pages, n_channels=n_ch, channel_index=0, n_frames=n_frames - 1
    )
    assert out.shape[0] == n_frames - 1
    assert float(out[2, 0, 0]) == pytest.approx(_encode(2, 0))


def test_persisted_channel_on_reopen(tmp_path: Path) -> None:
    from manual_annotation_v2.store import AnnotationStore

    arr = np.zeros((4, 3, 8, 8), dtype=np.uint16)
    for t in range(4):
        for c in range(3):
            arr[t, c, 0, 0] = int(_encode(t, c))
    movie = tmp_path / "mov.tif"
    tifffile.imwrite(movie, arr)
    project = tmp_path / "proj"
    store = AnnotationStore.create(
        project, movie, channel_index=2, axes_override="TCYX"
    )
    assert store.movie_config.selected_channel == 2
    again = AnnotationStore.open(project)
    assert again.movie_config.selected_channel == 2
    assert float(again.stack[1, 0, 0]) == pytest.approx(_encode(1, 2))
