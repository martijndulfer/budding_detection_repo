"""End-to-end single-movie pipeline orchestration."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from pipeline.experiments.crop_detail_threshold.build_labelled_candidates import (
    build_labelled_candidates_for_eval_dirs,
)
from pipeline.experiments.crop_detail_threshold.run_lomo import _movie_config_path
from pipeline.experiments.crop_detail_threshold.run_research_inference import (
    run_research_inference_core,
    _load_candidates_for_movie,
    _strip_manual_labels,
)
from pipeline.experiments.crop_detail_threshold.research_inference.io import (
    resolve_eval_dir_inputs,
)
from pipeline.experiments.e2e_single_movie.config import E2eSingleMovieConfig, load_e2e_config
from pipeline.experiments.e2e_single_movie.validate import run_smoke_validation
from pipeline.experiments.crop_detail_threshold.setup_lineage_infer import (
    setup_eval_dir_for_lineage_infer,
)
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)


def _expand(path: str | Path) -> Path:
    return Path(expand_path(str(path)))


def materialize_crop_run(cfg: E2eSingleMovieConfig) -> Path:
    """Symlink eval tree into crop_run/{approach}/eval_{stem} for research inference."""
    crop_root = cfg.out_root / "crop_run"
    eval_dst = crop_root / cfg.crop_detail_approach / f"eval_{cfg.movie_stem}"
    eval_src = cfg.eval_dir.resolve()
    if not eval_src.is_dir():
        raise FileNotFoundError(f"Missing eval dir after budseg: {eval_src}")
    eval_dst.parent.mkdir(parents=True, exist_ok=True)
    if eval_dst.exists() or eval_dst.is_symlink():
        if eval_dst.is_symlink() or eval_dst.is_file():
            eval_dst.unlink()
        elif eval_dst.is_dir() and not eval_dst.is_symlink():
            shutil.rmtree(eval_dst)
    eval_dst.symlink_to(eval_src, target_is_directory=True)
    return crop_root


def _run_budseg(cfg: E2eSingleMovieConfig) -> None:
    """Steps 1–5: TArrow train/load → features → segmentation → TAP buds → tracks."""
    cmd = [
        sys.executable,
        "-m",
        "pipeline.main_budding_segmentation",
        "--config",
        str(cfg.movie_config_path),
    ]
    phase = "budseg (steps 1-5"
    if cfg.tarrow_train:
        phase += ", TArrow train"
    phase += ")"
    logger.info("%s: %s", phase, " ".join(cmd))
    subprocess.run(cmd, check=True)


def _link_validation(cfg: E2eSingleMovieConfig) -> None:
    setup_eval_dir_for_lineage_infer(
        eval_dir=cfg.eval_dir,
        production_eval_dir=cfg.eval_dir,
        refresh_frozen=False,
    )


def _build_labelled_csv(cfg: E2eSingleMovieConfig) -> Path | None:
    features_dir = cfg.out_root / "features"
    labelled_path = features_dir / "candidates_labelled.csv"
    if labelled_path.is_file():
        return labelled_path
    try:
        movie_cfg = _movie_config_path(
            Path(cfg.movie_config_path).parent,
            cfg.delta_pattern,
            cfg.movie,
        )
    except FileNotFoundError:
        logger.warning("No movie config for labelled features: %s", cfg.movie)
        return None
    try:
        build_labelled_candidates_for_eval_dirs(
            eval_dirs_by_stem={cfg.movie_stem: cfg.eval_dir},
            movies=[cfg.movie],
            movie_config_paths={cfg.movie: movie_cfg},
            out_dir=features_dir,
        )
    except Exception as exc:
        logger.warning("Could not build labelled features: %s", exc)
        return None
    return labelled_path if labelled_path.is_file() else None


def _run_research_inference(cfg: E2eSingleMovieConfig, *, labelled_csv: Path | None) -> Path:
    crop_root = materialize_crop_run(cfg)
    config_dir = cfg.movie_config_path.parent
    out = cfg.out_root / "research_inference"
    candidates, cells, buds, warnings = resolve_eval_dir_inputs(
        crop_run_root=crop_root,
        approach=cfg.crop_detail_approach,
        movies=[cfg.movie],
        config_dir=config_dir,
        delta_pattern=cfg.delta_pattern,
        load_candidates_fn=_load_candidates_for_movie,
        strip_manual_fn=_strip_manual_labels,
    )
    mother_model = cfg.inference_model
    bundle_path = cfg.model_bundle_path
    bundle_root = cfg.bundle_root
    if bundle_path is not None:
        mother_model = "bundle"

    return run_research_inference_core(
        candidates=candidates,
        cell_regions=cells,
        bud_regions=buds,
        out=out,
        mother_model=mother_model,
        bundle_path=bundle_path,
        bundle_root=bundle_root if bundle_path is None else None,
        labelled_csv=labelled_csv,
        input_files={
            "crop_run_root": str(crop_root),
            "approach": cfg.crop_detail_approach,
            "movies": cfg.movie,
            "e2e_config": str(cfg.movie_config_path),
        },
        warnings=warnings,
        seed=cfg.pipeline.seed,
        expected_movies=[cfg.movie],
    )


def _run_lineage_pipeline(cfg: E2eSingleMovieConfig) -> None:
    run_cfg = cfg.out_root / "lineage_run_config.yaml"
    raw = yaml.safe_load(cfg.movie_config_path.read_text(encoding="utf-8")) or {}
    raw["mode"] = "inference"
    lineage = dict(raw.get("lineage") or {})
    if cfg.model_bundle_path:
        lineage["model_bundle_path"] = str(cfg.model_bundle_path.resolve())
    raw["lineage"] = lineage
    run_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "pipeline.main_lineage_assignment",
        "--config",
        str(run_cfg),
        "--experiment-dir",
        str(cfg.experiment_dir),
    ]
    logger.info("Lineage pipeline (steps 6-8): %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _write_e2e_report(cfg: E2eSingleMovieConfig, manifest: dict[str, Any]) -> Path:
    report = cfg.out_root / "e2e_report.md"
    lines = [
        "# E2E single-movie report",
        "",
        f"- Movie: **{cfg.movie}** (`{cfg.movie_stem}`)",
        f"- Config: `{cfg.movie_config_path}`",
        f"- Experiment: `{cfg.experiment_dir}`",
        f"- TArrow train: `{cfg.tarrow_train}`",
        f"- Inference model: `{cfg.inference_model}`",
        "",
        "## Phases",
        "",
    ]
    for phase, status in manifest.get("phases", {}).items():
        lines.append(f"- {phase}: {status}")
    if (cfg.out_root / "research_inference" / "REPORT.md").is_file():
        lines.extend(
            [
                "",
                "## Research inference",
                "",
                f"See `{cfg.out_root / 'research_inference' / 'REPORT.md'}`",
            ]
        )
    step8 = cfg.eval_dir / "step8_validation" / "step8_mother_ranker_validation_summary.json"
    if step8.is_file():
        data = json.loads(step8.read_text(encoding="utf-8"))
        acc = data.get("validation_accuracy", data.get("top1_accuracy"))
        lines.extend(["", "## Step 8 validation", "", f"- Mother ranker top-1: **{acc}**"])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_e2e(
    cfg: E2eSingleMovieConfig,
    *,
    smoke_test: bool = False,
) -> dict[str, Any]:
    cfg.out_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "smoke_test": smoke_test,
        "config": cfg.to_dict(),
        "phases": {},
    }

    smoke = run_smoke_validation(cfg)
    smoke.write(cfg.out_root / "smoke_report.json")
    if smoke_test:
        manifest["phases"]["smoke_validation"] = "ok" if smoke.ok else "failed"
        manifest["smoke_ok"] = smoke.ok
        (cfg.out_root / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        if not smoke.ok:
            raise RuntimeError(f"Smoke validation failed; see {cfg.out_root / 'smoke_report.json'}")
        return manifest

    if not smoke.ok:
        logger.warning("Smoke preflight had warnings; continuing (see smoke_report.json)")

    if cfg.run_budseg:
        _run_budseg(cfg)
        _link_validation(cfg)
        manifest["phases"]["budseg"] = (
            "done (includes TArrow training)" if cfg.tarrow_train else "done"
        )

    labelled_csv: Path | None = None
    if cfg.run_research_inference or cfg.run_step8_validation:
        labelled_csv = _build_labelled_csv(cfg)

    if cfg.run_research_inference:
        infer_out = _run_research_inference(cfg, labelled_csv=labelled_csv)
        manifest["phases"]["research_inference"] = str(infer_out)
        manifest["research_inference_report"] = str(infer_out / "REPORT.md")

    if cfg.run_lineage_pipeline:
        _run_lineage_pipeline(cfg)
        manifest["phases"]["lineage_pipeline"] = "done"

    if cfg.run_step8_validation and not cfg.run_lineage_pipeline:
        if labelled_csv and cfg.run_research_inference:
            manifest["phases"]["step8_validation"] = (
                "covered_by_research_inference_validation_metrics"
            )
        else:
            manifest["phases"]["step8_validation"] = "skipped (enable run_lineage_pipeline)"

    _write_e2e_report(cfg, manifest)
    (cfg.out_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/pipeline_config_e2e_base.yaml"),
    )
    p.add_argument(
        "--movie-config",
        type=Path,
        default=Path("configs/pipeline_config_e2e_mov1.yaml"),
    )
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--job-id", default="local")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_e2e_config(
        base_config_path=args.base_config,
        movie_config_path=args.movie_config,
        out_root=args.out_root,
        job_id=str(args.job_id),
    )
    manifest = run_e2e(cfg, smoke_test=args.smoke_test)
    print(json.dumps(manifest, indent=2))
    if args.smoke_test and not manifest.get("smoke_ok", True):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
