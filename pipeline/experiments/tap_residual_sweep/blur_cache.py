"""Cache Gaussian-blurred TAP residual stacks (compute once, re-threshold many times)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pipeline.tap_residual_bud_extraction import compute_tap_residual_blurred

logger = logging.getLogger(__name__)


def blur_cache_root(out_dir: str | Path, blur_sigma: float) -> Path:
    return Path(out_dir) / f"blur_cache_sigma_{float(blur_sigma):.2f}"


def blurred_stack_path(cache_dir: Path, movie: str) -> Path:
    return cache_dir / movie / "tap_residual_blurred.npy"


def load_blur_cache_meta(cache_dir: Path) -> dict[str, Any]:
    meta_path = cache_dir / "blur_cache_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Blur cache metadata missing: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def materialize_blur_cache(
    *,
    movie_specs: Sequence,
    blur_sigma: float,
    feature_channel: int,
    out_dir: str | Path,
    source: str | None = None,
) -> Path:
    """
    Write per-movie ``tap_residual_blurred.npy`` stacks if not already present.

    Returns the cache directory path.
    """
    cache_dir = blur_cache_root(out_dir, blur_sigma)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "blur_cache_meta.json"

    if meta_path.is_file():
        meta = load_blur_cache_meta(cache_dir)
        missing = [
            movie.name
            for movie in movie_specs
            if not blurred_stack_path(cache_dir, movie.name).is_file()
        ]
        if not missing:
            logger.info(
                "Reusing blur cache at %s (sigma=%.2f, n_movies=%d)",
                cache_dir,
                float(meta.get("blur_sigma", blur_sigma)),
                len(movie_specs),
            )
            return cache_dir
        logger.info("Blur cache incomplete; rebuilding missing movies: %s", missing)

    logger.info(
        "Materializing blur cache sigma=%.2f feature_channel=%d -> %s",
        blur_sigma,
        feature_channel,
        cache_dir,
    )
    channel_idx = int(feature_channel) - 1
    for movie in movie_specs:
        features = np.load(movie.features_npz)["features"]
        if channel_idx < 0 or channel_idx >= features.shape[1]:
            raise ValueError(
                f"Feature channel {feature_channel} out of range for {movie.name}"
            )
        channel_stack = features[:, channel_idx, :, :]
        blurred = compute_tap_residual_blurred(channel_stack, blur_sigma=float(blur_sigma))
        movie_dir = cache_dir / movie.name
        movie_dir.mkdir(parents=True, exist_ok=True)
        np.save(blurred_stack_path(cache_dir, movie.name), blurred.astype(np.float32))
        logger.info("  %s: blurred stack %s", movie.name, blurred.shape)

    meta = {
        "blur_sigma": float(blur_sigma),
        "feature_channel": int(feature_channel),
        "movies": [movie.name for movie in movie_specs],
        "source": source,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return cache_dir


def load_blurred_stack(cache_dir: Path, movie: str) -> np.ndarray:
    path = blurred_stack_path(cache_dir, movie)
    if not path.is_file():
        raise FileNotFoundError(f"Missing blurred stack for {movie}: {path}")
    return np.load(path)
