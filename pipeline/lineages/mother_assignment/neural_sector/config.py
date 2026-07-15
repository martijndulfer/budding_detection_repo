"""Configuration for self-supervised sector-phase experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


DEFAULT_ANCHOR_LABELLING: Dict[str, Any] = {
    "bud_match_radius_px": 15.0,
    "mother_match_radius_px": 25.0,
    "temporal_tolerance_frames": 3,
    "segmentation_frame_offset": 0,
    "drop_unmatched_anchors": False,
    "require_mother_within_radius": True,
    "min_mother_roi_overlap_fraction_cell": 0.5,
    "min_mother_roi_overlap_fraction_roi": 0.3,
    "mother_overlap_scan_propagated_frames": True,
}


DEFAULT_SECTOR: Dict[str, Any] = {
    "frame_pad_before": 5,
    "frame_pad_after": 5,
    "birth_label_frames": 4,
    "n_radial": 16,
    "n_theta": 128,
    "sector_width_bins": 16,
    "r_inner_px": 4.0,
    "r_outer_px": 40.0,
    "input_channels": ["raw", "prebirth_sub", "temporal_diff"],
    "image_norm": "percentile",
    "image_percentile_low": 1.0,
    "image_percentile_high": 99.0,
    "phase_pre_tau_max": -2,
    "phase_birth_tau_min": -1,
    "phase_birth_tau_max": 1,
    "phase_post_tau_min": 2,
    "sectors_per_event_train": 16,
    "epochs": 15,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "num_workers": 0,
    "seed": 7,
    "device": "auto",
    "hidden_channels": 32,
    "early_stop_patience": 5,
    "val_fraction": 0.1,
    "checkpoint_mode": "auto",
    "min_train_events": 8,
    "min_train_sectors": 64,
    "candidate_angle_half_width_bins": 8,
    "eval_theta_stride": 1,
    "eval_batch_size": 32,
    "force_include_manual_mother": False,
}


@dataclass
class SectorExperimentConfig:
    """Resolved sector experiment configuration."""

    raw_movies: Dict[str, Dict[str, str]]
    candidate_generation: Dict[str, Any]
    interpretable_features: Dict[str, Any]
    sector: Dict[str, Any]
    centroid_anchor_labelling: Dict[str, Any] = field(default_factory=dict)
    image_channel_index: int = 0
    seed: int = 7
    output_dir: Optional[str] = None

    @property
    def movies(self) -> List[str]:
        return sorted(self.raw_movies.keys())

    def movie_cfg(self, movie: str) -> Dict[str, str]:
        if movie not in self.raw_movies:
            raise KeyError(f"Movie {movie!r} not in config raw_movies")
        return dict(self.raw_movies[movie])

    def sector_get(self, key: str, default: Any = None) -> Any:
        if key in self.sector:
            return self.sector[key]
        return DEFAULT_SECTOR.get(key, default)


def _load_mapping(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("YAML config requires PyYAML")
        return yaml.safe_load(text) or {}
    raise ValueError(f"Unsupported config extension: {path.suffix}")


def load_sector_config(path: str | Path) -> SectorExperimentConfig:
    cfg = _load_mapping(Path(path))
    if "raw_movies" not in cfg:
        raise ValueError("Config must contain raw_movies")

    sector = dict(DEFAULT_SECTOR)
    sector.update(cfg.get("sector", {}))
    if "neural" in cfg and "sector" not in cfg:
        sector.update({k: v for k, v in cfg["neural"].items() if k in DEFAULT_SECTOR or k.startswith("phase_")})

    interp = dict(cfg.get("interpretable_features", {}))
    interp.setdefault("force_include_manual_mother", sector.get("force_include_manual_mother", False))

    anchor_labelling = dict(DEFAULT_ANCHOR_LABELLING)
    anchor_labelling.update(cfg.get("centroid_anchor_labelling", {}) or {})

    return SectorExperimentConfig(
        raw_movies=dict(cfg["raw_movies"]),
        candidate_generation=dict(cfg.get("candidate_generation", {})),
        interpretable_features=interp,
        sector=sector,
        centroid_anchor_labelling=anchor_labelling,
        image_channel_index=int(cfg.get("image_channel_index", 0)),
        seed=int(cfg.get("seed", sector.get("seed", 7))),
        output_dir=cfg.get("output_dir"),
    )


def resolve_config_path(path: str | Path, repo_root: Optional[Path] = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    root = repo_root or Path(__file__).resolve().parents[4]
    candidate = root / p
    return candidate if candidate.exists() else p
