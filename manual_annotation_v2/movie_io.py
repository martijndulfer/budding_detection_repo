"""TIFF loading with metadata-aware axis resolution (no silent channel guesses)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile


@dataclass
class MovieLoadConfig:
    movie_path: str
    original_shape: list[int]
    original_dtype: str
    original_axes: str
    resolved_axes: str
    selected_channel: int
    selected_z: int | None
    n_frames: int
    height: int
    width: int
    page_interleaving: str | None = None
    frame_index_convention: str = "1-based-on-disk"
    fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MovieLoadConfig:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})  # type: ignore[arg-type]


def _fingerprint(path: Path, shape: tuple[int, ...], dtype: str) -> str:
    st = path.stat()
    return f"{path.name}:{st.st_size}:{shape}:{dtype}"


def inspect_tiff(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0] if tf.series else None
        axes = getattr(series, "axes", None) if series is not None else None
        shape = tuple(series.shape) if series is not None else tuple(tf.asarray().shape)
        dtype = str(series.dtype) if series is not None else str(tf.asarray().dtype)
        ij = None
        try:
            ij = tf.imagej_metadata
        except Exception:
            ij = None
        return {
            "path": str(path),
            "shape": list(shape),
            "dtype": dtype,
            "axes": axes,
            "n_pages": len(tf.pages),
            "imagej_metadata": bool(ij),
            "ome": tf.is_ome,
        }


_KNOWN_AXIS_CHARS = set("TCZYXS")


def _metadata_axes_usable(axes: str | None, shape: tuple[int, ...]) -> bool:
    """Reject tifffile placeholders (e.g. Q) and ImageJ time-as-channel mislabels."""
    if not axes:
        return False
    axes_u = str(axes).upper()
    if any(ch not in _KNOWN_AXIS_CHARS for ch in axes_u):
        return False
    # Plain 3-D stacks written with imagej=True often become CYX with C=T.
    if axes_u == "CYX" and len(shape) == 3 and shape[0] > 16:
        return False
    if axes_u == "ZYX" and len(shape) == 3 and shape[0] > 16:
        return False
    return True


def resolve_axes(shape: tuple[int, ...], axes: str | None) -> str:
    """Return best-effort axis string; prefer usable metadata, else shape heuristics."""
    if _metadata_axes_usable(axes, shape):
        return str(axes).upper()
    if len(shape) == 2:
        return "YX"
    if len(shape) == 3:
        return "TYX"
    if len(shape) == 4:
        # Prefer TCYX when second dim looks like channels (small).
        if shape[1] <= 16 and shape[0] > shape[1]:
            return "TCYX"
        if shape[0] <= 16:
            return "CTYX"
        return "TCYX"
    if len(shape) == 5:
        return "TCZYX"
    raise ValueError(f"Unsupported shape {shape}")


def extract_interleaved_channel(
    pages: np.ndarray,
    *,
    n_channels: int,
    channel_index: int,
    n_frames: int | None = None,
) -> np.ndarray:
    """Extract one channel from a flat TC-interleaved page stack ``(P,Y,X)``.

    Missing trailing pages are allowed only when the caller has already
    confirmed the layout; gaps are reported via ``ValueError`` if a required
    frame/channel page is absent mid-stack.
    """
    if pages.ndim != 3:
        raise ValueError(f"Expected page stack (P,Y,X), got {pages.shape}")
    n_pages = int(pages.shape[0])
    if n_channels < 1:
        raise ValueError("n_channels must be >= 1")
    if not (0 <= channel_index < n_channels):
        raise ValueError(f"channel_index {channel_index} out of range for {n_channels}")
    max_frames = (n_pages + n_channels - 1) // n_channels
    if n_frames is None:
        n_frames = max_frames
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    out = np.empty((n_frames, pages.shape[1], pages.shape[2]), dtype=pages.dtype)
    for t in range(n_frames):
        page = t * n_channels + int(channel_index)
        if page >= n_pages:
            raise ValueError(
                f"Missing page {page} for frame {t} channel {channel_index} "
                f"(only {n_pages} pages). Confirm layout / missing-page location "
                "before extracting an incomplete stack."
            )
        out[t] = pages[page]
    return np.asarray(out, dtype=np.float32)


def extract_tyx(
    arr: np.ndarray,
    axes: str,
    *,
    channel_index: int = 0,
    z_index: int | None = 0,
) -> np.ndarray:
    """Extract ``(T,Y,X)`` from an array given an axis string."""
    axes = axes.upper()
    data = np.asarray(arr)
    # Drop singleton Z if present and not requested specially.
    while "Z" in axes and data.shape[axes.index("Z")] == 1:
        zpos = axes.index("Z")
        data = np.squeeze(data, axis=zpos)
        axes = axes[:zpos] + axes[zpos + 1 :]

    if axes == "YX":
        stack = data[np.newaxis, ...]
    elif axes == "TYX":
        stack = data
    elif axes == "TCYX":
        stack = data[:, int(channel_index)]
    elif axes == "CTYX":
        stack = data[int(channel_index)]
    elif axes == "TYXC":
        stack = data[..., int(channel_index)]
    elif axes == "TZYX":
        z = 0 if z_index is None else int(z_index)
        stack = data[:, z]
    elif axes == "TCZYX":
        z = 0 if z_index is None else int(z_index)
        stack = data[:, int(channel_index), z]
    else:
        raise ValueError(
            f"Unsupported/ambiguous axes {axes!r} for shape {data.shape}. "
            "Provide an explicit MovieLoadConfig."
        )
    if stack.ndim != 3:
        raise ValueError(f"Expected (T,Y,X), got {stack.shape} from axes={axes}")
    return np.asarray(stack, dtype=np.float32)


def load_movie_with_config(
    path: str | Path,
    *,
    channel_index: int = 0,
    z_index: int | None = 0,
    axes_override: str | None = None,
) -> tuple[np.ndarray, MovieLoadConfig]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with tifffile.TiffFile(str(path)) as tf:
        series = tf.series[0]
        arr = series.asarray()
        meta_axes = getattr(series, "axes", None)
    if axes_override:
        axes = str(axes_override).upper()
    else:
        axes = resolve_axes(tuple(arr.shape), meta_axes)
    stack = extract_tyx(arr, axes, channel_index=channel_index, z_index=z_index)
    cfg = MovieLoadConfig(
        movie_path=str(path.resolve()),
        original_shape=list(arr.shape),
        original_dtype=str(arr.dtype),
        original_axes=str(meta_axes or ""),
        resolved_axes=axes,
        selected_channel=int(channel_index),
        selected_z=z_index,
        n_frames=int(stack.shape[0]),
        height=int(stack.shape[1]),
        width=int(stack.shape[2]),
        fingerprint=_fingerprint(path, tuple(arr.shape), str(arr.dtype)),
    )
    return stack, cfg
