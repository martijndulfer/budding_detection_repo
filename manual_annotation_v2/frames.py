"""Frame indexing conventions.

On-disk and UI labels are **1-based** (first movie slice = frame 1), matching
ImageJ/Fiji macros and pipeline ``regions.csv`` / ``t_birth``.

Numpy / Napari array indices are **0-based**.
"""

from __future__ import annotations


def pipeline_frame_to_index(frame_1based: int) -> int:
    """Convert a 1-based stored/display frame to a 0-based array index."""
    return int(frame_1based) - 1


def index_to_pipeline_frame(index_0based: int) -> int:
    """Convert a 0-based array index to a 1-based stored/display frame."""
    return int(index_0based) + 1


def clip_frame_window(
    frames_1based: list[int] | range,
    *,
    n_frames: int,
) -> list[int]:
    """Keep 1-based frames that fall inside ``[1, n_frames]``."""
    lo, hi = 1, int(n_frames)
    return [int(f) for f in frames_1based if lo <= int(f) <= hi]


def bud_window(t_birth: int, *, n_frames: int) -> list[int]:
    """Bud propagation frames: ``[t, t+1, t+2, t+3]`` clipped to the movie."""
    t = int(t_birth)
    return clip_frame_window([t, t + 1, t + 2, t + 3], n_frames=n_frames)


def mother_window(t_birth: int, *, n_frames: int) -> list[int]:
    """Mother propagation frames: ``[t-3 … t+3]`` clipped to the movie."""
    t = int(t_birth)
    return clip_frame_window(range(t - 3, t + 4), n_frames=n_frames)
