"""
Train mother-assignment bundles for production (thesis-aligned schedules).

Writes bundles under ``{experiment_dir}/{model_id}/model_bundle.joblib`` so Step 6
inference via ``main_lineage_assignment`` resolves them automatically.

Training regimes (``mother_assignment.training_regime`` or ``--training-regime``):
  - ``pseudo`` (default): self-supervised pseudo-label ExtraTrees (thesis ``train_full_all_detected_for_family``)
  - ``supervised``: manual-label supervised training (thesis ``train_full_all_detected``)
  - ``lomo``: combinatorial hold-out folds + production bundle (thesis ``train_combinatorial_for_family`` / ``train_combinatorial_holdout``)
"""

from __future__ import annotations

import os

from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.phase_slurm_config import load_phase_run_settings
from pipeline.experiments.crop_detail_threshold.phase_slurm_prepare import prepare_phase_inputs
from pipeline.mother_assignment_settings import publish_bundle_to_experiment
from pipeline.paths import expand_path

logger = logging.getLogger(__name__)


def _build_condition_inputs(
    *,
    approach: str,
    labelled_csv: Path,
    crop_run_root: Path,
):
    from mother_assignment.thesis_results.discovery import ConditionInputs

    return ConditionInputs(
        crop_detail=approach,
        track_version="production",
        candidates_csv=Path(labelled_csv),
        bud_regions_csv=None,
        cell_regions_csv=None,
        crop_root=Path(crop_run_root),
    )


def _resolve_labelled_csv(
    *,
    settings,
    config_dir: Path,
    scratch_root: Path,
    job_id: str,
    tap_model_path: str | None,
    tap_train_movie: str | None,
) -> tuple[Path, Path]:
    from pipeline.experiments.crop_detail_threshold.phase_slurm_prepare import (
        prepare_phase_inputs,
    )

    manifest = prepare_phase_inputs(
        settings=settings,
        tap_model_path=Path(tap_model_path) if tap_model_path else None,
        tap_train_movie=tap_train_movie,
        scratch_root=scratch_root,
        job_id=job_id,
        phase="train",
    )
    if not manifest.labelled_csv:
        raise FileNotFoundError("Failed to resolve labelled candidate CSV for training.")
    return Path(manifest.labelled_csv), Path(manifest.crop_run_root)


def train_production_bundles(
    *,
    base_config_path: Path,
    out_root: Path,
    training_regime: str,
    train_model: str,
    publish: bool = True,
    overwrite: bool = False,
    scratch_root: Path | None = None,
    job_id: str = "local",
    tap_model_path: str | None = None,
    tap_train_movie: str | None = None,
) -> dict:
    from mother_assignment.thesis_results.model_families import get_model_family
    from mother_assignment.thesis_results.train_schedules import (
        train_combinatorial_for_family,
        train_combinatorial_holdout,
        train_full_all_detected,
        train_full_all_detected_for_family,
    )

    config = load_pipeline_config(base_config_path)
    ma = config.mother_assignment
    if ma is None:
        raise ValueError(f"mother_assignment section missing in {base_config_path}")

    settings = load_phase_run_settings(
        config_dir=base_config_path.parent,
        delta_pattern=base_config_path.stem.replace("pipeline_config_", "").replace("_base", ""),
    )

    scratch_root = Path(
        scratch_root
        or expand_path(f"/scratch/{os.environ.get('USER', 'local')}/runtime_data/yeast")
    )
    labelled_csv, crop_run_root = _resolve_labelled_csv(
        settings=settings,
        config_dir=Path(settings.config_dir),
        scratch_root=scratch_root,
        job_id=job_id,
        tap_model_path=tap_model_path or ma.tap_crop_run_root,
        tap_train_movie=tap_train_movie or ma.tap_train_movie,
    )
    inputs = _build_condition_inputs(
        approach=settings.approach,
        labelled_csv=labelled_csv,
        crop_run_root=crop_run_root,
    )
    family = get_model_family(train_model)
    regime = str(training_regime).strip().lower()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    model_out = out_root / train_model
    if model_out.exists() and not overwrite and (model_out / "bundles" / "model_bundle.joblib").is_file():
        logger.info("Skipping training (bundle exists): %s", model_out)
        result = {"bundle_dir": str(model_out / "bundles")}
    else:
        model_out.mkdir(parents=True, exist_ok=True)
        train_kwargs = dict(
            inputs=inputs,
            out_dir=model_out,
            candidate_filter=ma.candidate_filter,
            C_values=ma.C_values,
            seed=int(settings.seed),
            max_iter=int(ma.max_iter),
            class_weight=ma.class_weight,
            tune_c=bool(ma.tune_c),
            movies=settings.movies,
        )
        if regime == "supervised":
            if family.kind not in {"supervised", "label_free"}:
                logger.warning(
                    "training_regime=supervised with pseudo family %s; using supervised trainer on manual labels.",
                    family.id,
                )
            result = train_full_all_detected(
                inputs=inputs,
                out_dir=model_out,
                model_name=family.model,
                feature_set=family.effective_feature_set(),
                candidate_filter=ma.candidate_filter,
                C_values=ma.C_values,
                seed=int(settings.seed),
                max_iter=int(ma.max_iter),
                class_weight=ma.class_weight,
                movies=settings.movies,
            )
        elif regime == "lomo":
            if family.kind in {"pseudo", "hybrid"}:
                train_full_all_detected_for_family(
                    family,
                    event_universe=ma.event_universe,
                    **train_kwargs,
                )
                lomo_out = model_out / "combinatorial_holdout_all_detected"
                train_combinatorial_for_family(
                    family,
                    out_dir=lomo_out,
                    event_universe=ma.event_universe,
                    min_heldout=1,
                    max_heldout=1,
                    max_combinations=None,
                    **{k: v for k, v in train_kwargs.items() if k not in ("out_dir", "movies")},
                )
                result = {"bundle_dir": str(model_out / "bundles")}
            else:
                lomo_out = model_out / "combinatorial_holdout_all_detected"
                result = train_combinatorial_holdout(
                    inputs=inputs,
                    out_dir=lomo_out,
                    model_name=family.model,
                    feature_set=family.effective_feature_set(),
                    candidate_filter=ma.candidate_filter,
                    C_values=ma.C_values,
                    seed=int(settings.seed),
                    max_iter=int(ma.max_iter),
                    class_weight=ma.class_weight,
                    tune_c=bool(ma.tune_c),
                    min_heldout=1,
                    max_heldout=1,
                    max_combinations=None,
                )
                result = train_full_all_detected(
                    inputs=inputs,
                    out_dir=model_out,
                    model_name=family.model,
                    feature_set=family.effective_feature_set(),
                    candidate_filter=ma.candidate_filter,
                    C_values=ma.C_values,
                    seed=int(settings.seed),
                    max_iter=int(ma.max_iter),
                    class_weight=ma.class_weight,
                    movies=settings.movies,
                )
        else:
            if family.kind in {"pseudo", "hybrid"}:
                result = train_full_all_detected_for_family(
                    family,
                    event_universe=ma.event_universe,
                    **train_kwargs,
                )
            elif family.kind == "supervised":
                result = train_full_all_detected(
                    inputs=inputs,
                    out_dir=model_out,
                    model_name=family.model,
                    feature_set=family.effective_feature_set(),
                    candidate_filter=ma.candidate_filter,
                    C_values=ma.C_values,
                    seed=int(settings.seed),
                    max_iter=int(ma.max_iter),
                    class_weight=ma.class_weight,
                    movies=settings.movies,
                )
            else:
                raise ValueError(f"Training not supported for model family kind={family.kind!r}")

    bundle_dir = Path(result.get("bundle_dir", model_out / "bundles"))
    published_path = None
    if publish:
        experiment_dir = ma.resolved_experiment_dir(
            tarrow_experiment_dir=config.tarrow.experiment_dir,
        )
        published_path = publish_bundle_to_experiment(
            bundle_dir,
            experiment_dir,
            train_model,
        )
        logger.info("Published production bundle: %s", published_path)

    report = {
        "training_regime": regime,
        "train_model": train_model,
        "labelled_csv": str(labelled_csv),
        "bundle_dir": str(bundle_dir),
        "published_bundle": str(published_path) if published_path else None,
        "experiment_dir": str(
            ma.resolved_experiment_dir(tarrow_experiment_dir=config.tarrow.experiment_dir)
        ),
    }
    (out_root / "REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train production mother-assignment bundles")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pipeline_config_delta_1_base.yaml"),
        help="Base pipeline YAML (must include mother_assignment section)",
    )
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--training-regime",
        choices=("pseudo", "supervised", "lomo"),
        default=None,
        help="Override mother_assignment.training_regime",
    )
    parser.add_argument("--train-model", default=None, help="Override mother_assignment.train_model")
    parser.add_argument("--no-publish", action="store_true", help="Do not copy bundle into experiment_dir")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scratch-root", type=Path, default=None)
    parser.add_argument("--job-id", default="local")
    parser.add_argument("--tap-model-path", default=None)
    parser.add_argument("--tap-train-movie", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_pipeline_config(args.config)
    ma = cfg.mother_assignment
    if ma is None:
        raise SystemExit(f"mother_assignment section required in {args.config}")

    regime = args.training_regime or ma.training_regime
    train_model = args.train_model or ma.effective_train_model

    report = train_production_bundles(
        base_config_path=args.config,
        out_root=args.out_root,
        training_regime=regime,
        train_model=train_model,
        publish=not args.no_publish,
        overwrite=args.overwrite,
        scratch_root=args.scratch_root,
        job_id=args.job_id,
        tap_model_path=args.tap_model_path,
        tap_train_movie=args.tap_train_movie,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
