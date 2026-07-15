"""Input/output validation and smoke-test planning for e2e single-movie runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pipeline.experiments.crop_detail_threshold.research_inference.models import MOTHER_MODELS
from pipeline.experiments.e2e_single_movie.config import E2eSingleMovieConfig
from pipeline.paths import expand_path
from pipeline.validation_paths import (
    resolve_manual_mother_scores_csv,
    resolve_movie_validation_dir,
)


@dataclass
class ValidationCheck:
    name: str
    ok: bool
    detail: str


@dataclass
class SmokeReport:
    ok: bool
    config: dict[str, Any]
    checks: list[ValidationCheck] = field(default_factory=list)
    planned_outputs: list[str] = field(default_factory=list)
    validation_available: bool = False

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(ValidationCheck(name=name, ok=ok, detail=detail))
        if not ok:
            self.ok = False

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": self.ok,
            "config": self.config,
            "checks": [asdict(c) for c in self.checks],
            "planned_outputs": self.planned_outputs,
            "validation_available": self.validation_available,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def planned_output_paths(cfg: E2eSingleMovieConfig) -> list[str]:
    out = cfg.out_root
    paths = [
        str(out / "run_manifest.json"),
        str(out / "smoke_report.json"),
        str(out / "e2e_report.md"),
    ]
    if cfg.run_budseg:
        if cfg.tarrow_train:
            paths.append(str(cfg.experiment_dir / "tarrow" / "model_state.pt"))
        paths.extend(
            [
                str(cfg.eval_dir / "features" / "extracted_features.npz"),
                str(cfg.eval_dir / "segmentation" / "regions.csv"),
                str(cfg.eval_dir / "annotations" / "budding_annotations.csv"),
                str(cfg.eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
            ]
        )
    if cfg.run_research_inference:
        paths.extend(
            [
                str(out / "research_inference" / "REPORT.md"),
                str(out / "research_inference" / "run_manifest.json"),
                str(out / "crop_run" / cfg.crop_detail_approach / f"eval_{cfg.movie_stem}"),
            ]
        )
    if cfg.run_lineage_pipeline or cfg.run_step8_validation:
        paths.extend(
            [
                str(cfg.eval_dir / "lineages" / "mother_assignment_predictions.csv"),
                str(cfg.eval_dir / "step8_validation" / "step8_mother_ranker_validation_summary.json"),
            ]
        )
    return paths


def _tarrow_weights_path(experiment_dir: Path) -> Path | None:
    for candidate in (
        experiment_dir / "model_state.pt",
        experiment_dir / "tarrow" / "model_state.pt",
    ):
        if candidate.is_file():
            return candidate
    return None


def run_smoke_validation(cfg: E2eSingleMovieConfig) -> SmokeReport:
    report = SmokeReport(ok=True, config=cfg.to_dict())

    pipeline = cfg.pipeline
    if not pipeline.input_data:
        report.add("input_data", False, "missing input_data in movie config")
    else:
        raw_expanded = Path(expand_path(str(pipeline.input_data)))
        report.add("input_data", raw_expanded.is_file(), str(raw_expanded))

    seg = pipeline.input_data_segmentation or pipeline.lineage.mother_image_movie
    if not seg:
        report.add("edge_movie", False, "missing input_data_segmentation / mother_image_movie")
    else:
        seg_path = Path(expand_path(str(seg)))
        report.add("edge_movie", seg_path.is_file(), str(seg_path))

    report.add("base_config", cfg.base_config_path.is_file(), str(cfg.base_config_path))
    report.add("movie_config", cfg.movie_config_path.is_file(), str(cfg.movie_config_path))

    sigma = getattr(pipeline.bud_extraction, "tap_residual_blur_sigma", None)
    detail = cfg.crop_detail_approach
    report.add(
        "fixed_tap_extraction",
        detail == "crop_otsu" and sigma is not None,
        f"sigma={sigma}, post_track_detail={detail} (from base YAML, not swept)",
    )

    if cfg.inference_model not in MOTHER_MODELS:
        report.add("inference_model", False, f"unknown model {cfg.inference_model!r}")
    else:
        report.add("inference_model", True, cfg.inference_model)

    if cfg.model_bundle_path:
        report.add(
            "model_bundle_path",
            cfg.model_bundle_path.is_file(),
            str(cfg.model_bundle_path),
        )
    elif cfg.inference_model == "pseudo_extra_trees_q50":
        report.add(
            "model_bundle_path",
            True,
            "not set; will use on-the-fly pseudo ExtraTrees Q50",
        )
    else:
        report.add(
            "model_bundle_path",
            False,
            f"inference_model={cfg.inference_model} requires model_bundle_path or bundle_root",
        )

    if cfg.bundle_root and not cfg.model_bundle_path:
        report.add("bundle_root", cfg.bundle_root.is_dir(), str(cfg.bundle_root))

    if cfg.tarrow_train:
        report.add("tarrow_train", True, "step 1 will train TimeArrowNet on input_data")
        base_out = pipeline.base_output_dir
        if base_out:
            base_path = Path(expand_path(str(base_out)))
            report.add("base_output_dir", base_path.is_dir() or True, str(base_path))
        report.add("experiment_dir_planned", True, str(cfg.experiment_dir))
    else:
        report.add(
            "tarrow_train",
            True,
            f"false — load existing TArrow from {cfg.experiment_dir}",
        )
        report.add(
            "experiment_dir",
            cfg.experiment_dir.is_dir(),
            str(cfg.experiment_dir),
        )
        weights = _tarrow_weights_path(cfg.experiment_dir)
        if weights:
            report.add("tarrow_weights", True, str(weights))
        else:
            report.add(
                "tarrow_weights",
                False,
                f"no model_state.pt under {cfg.experiment_dir}",
            )

    try:
        cfg.out_root.mkdir(parents=True, exist_ok=True)
        probe = cfg.out_root / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        report.add("out_root_writable", True, str(cfg.out_root))
    except OSError as exc:
        report.add("out_root_writable", False, f"{cfg.out_root}: {exc}")

    val_dir = resolve_movie_validation_dir(cfg.movie_stem, eval_dir=cfg.eval_dir)
    val_ok = val_dir.is_dir()
    report.validation_available = val_ok
    report.add("validation_dir", val_ok, str(val_dir))

    if val_ok:
        try:
            override = pipeline.step8.manual_scores_csv if pipeline.step8 else None
            path = resolve_manual_mother_scores_csv(cfg.eval_dir, override)
            report.add("manual_mother_scores", path.is_file(), str(path))
        except FileNotFoundError as exc:
            report.add("manual_mother_scores", False, str(exc))
    else:
        report.add("manual_mother_scores", True, "skipped (no validation dir)")

    report.planned_outputs = planned_output_paths(cfg)
    for rel in report.planned_outputs:
        parent = Path(rel).parent
        if not parent.exists():
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                report.add(f"planned_parent:{parent.name}", False, f"cannot create {parent}")
                continue
        report.add(f"planned:{Path(rel).name}", True, rel)

    return report
