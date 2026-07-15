#!/usr/bin/env bash
#SBATCH --job-name=tap_v2_lomo
#SBATCH --time=06:00:00
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=8
#SBATCH --partition=regularshort
#SBATCH --export=ALL
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# TAP v2 joint trackpy winner → LOMO + existing-bundle inference (Steps 6-8)
# ==============================================================================
#
# Isolated scratch experiment: production segmentation frozen (read-only copy),
# budding artifacts from phase_trackpy_joint winner. No re-segmentation.
#
# Tests (TEST env var):
#   infer — existing production pairwise_logreg bundle + fresh candidate features
#   lomo  — LOMO train thesis_final_13 + Steps 6-8 with LOMO bundles
#   all   — infer then lomo (default)
#
# Outputs (never overwrite production delta_1 eval dirs or bundles):
#   RUN_DIR/experiment/              scratch eval_mov*
#   RUN_DIR/results/infer/           Step 8 copies (existing bundle)
#   RUN_DIR/results/lomo/            Step 8 copies (LOMO bundle)
#   mother_assignment_tap_v2_joint_lomo/   LOMO training artifacts
#
# Usage:
#   sbatch scripts/slurm_tap_v2_joint_trackpy_lomo_tests.sh delta_1
#   TEST=lomo sbatch scripts/slurm_tap_v2_joint_trackpy_lomo_tests.sh delta_1
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP V2 JOINT TRACKPY → LOMO + INFERENCE TESTS (STEPS 6-8)"
echo "================================================================================"
echo "Job ID:   ${SLURM_JOB_ID:-local}"
echo "Job Name: ${SLURM_JOB_NAME:-tap_v2_lomo}"
echo "Node:     ${SLURM_NODELIST:-local}"
echo "Started:  $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
TEST="${TEST:-all}"
USE_CENTROID_ANCHOR_LABELS="${USE_CENTROID_ANCHOR_LABELS:-1}"
BOOTSTRAP_N="${BOOTSTRAP_N:-2000}"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
BEST_WINNERS_JSON="${BEST_WINNERS_JSON:-${SCRATCH_ROOT}/tap_residual_sweep/v2/phase_trackpy_joint/best_winners.json}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
PRODUCTION_BUNDLE="${PRODUCTION_BUNDLE:-${PRODUCTION_EXPERIMENT_DIR}/pairwise_logreg/model_bundle.joblib}"
EXPERIMENTS_CONFIG="${EXPERIMENTS_CONFIG:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config_tap_v2_joint_lomo.json}"

RUN_DIR="${SCRATCH_ROOT}/tmp/tap_v2_joint_lomo_${SLURM_JOB_ID:-local_$$}"
SCRATCH_EXPERIMENT_DIR="$RUN_DIR/experiment"
OVERLAY_CONFIG_DIR="$RUN_DIR/overlay_configs"
MANIFEST_PATH="$RUN_DIR/lomo_manifest.json"
FEATURES_CONFIG_JSON="$RUN_DIR/interpretable_features_config.json"
ACTIVE_CONFIG_LIST="$RUN_DIR/active_overlay_configs.txt"

mkdir -p "$RUN_DIR" "$OVERLAY_CONFIG_DIR" "${SCRATCH_ROOT}/slurm_logs"

should_run() {
  local target="$1"
  [[ "$TEST" == "all" || "$TEST" == "$target" ]]
}

STAGE_NAMES=("PHASE 0 SETUP")
if should_run infer; then STAGE_NAMES+=("TEST B INFER"); fi
if should_run lomo; then STAGE_NAMES+=("TEST A LOMO MANIFEST" "TEST A LOMO FEATURES" "TEST A LOMO TRAIN" "TEST A LOMO STEP6-8"); fi
TOTAL_STAGES=${#STAGE_NAMES[@]}
COMPLETED_STAGES=0

stage_start() {
  local name="$1"
  local pct=$(( COMPLETED_STAGES * 100 / TOTAL_STAGES ))
  echo ""
  echo "[Progress][Overall] ${pct}% (${COMPLETED_STAGES}/${TOTAL_STAGES} stages done)"
  echo "[Progress][Stage] START ${name}"
  echo "--------------------------------------------------------------------------------"
}

stage_done() {
  local name="$1"
  COMPLETED_STAGES=$((COMPLETED_STAGES + 1))
  local pct=$(( COMPLETED_STAGES * 100 / TOTAL_STAGES ))
  echo "[Progress][Stage] DONE ${name}"
  echo "[Progress][Overall] ${pct}% (${COMPLETED_STAGES}/${TOTAL_STAGES} stages done)"
}

ALL_MOVIE_CONFIGS=(
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
BASE_CONFIG_FILES=()
for cfg in "${ALL_MOVIE_CONFIGS[@]}"; do
  if [[ -f "$cfg" ]]; then
    BASE_CONFIG_FILES+=("$cfg")
    echo "  ✓ Movie config: $cfg"
  else
    echo "  (skip) missing: $cfg"
  fi
done
if [[ ${#BASE_CONFIG_FILES[@]} -lt 2 ]]; then
  echo "ERROR: Need at least 2 movie configs; found ${#BASE_CONFIG_FILES[@]}"
  exit 1
fi
if [[ ! -f "$BEST_WINNERS_JSON" ]]; then
  echo "ERROR: best_winners.json not found: $BEST_WINNERS_JSON"
  exit 1
fi
if [[ ! -f "$PRODUCTION_BUNDLE" ]]; then
  echo "ERROR: Production bundle not found: $PRODUCTION_BUNDLE"
  exit 1
fi

echo ""
echo "Configuration:"
echo "  DELTA_PATTERN            = $DELTA_PATTERN"
echo "  TEST                     = $TEST"
echo "  BEST_WINNERS_JSON        = $BEST_WINNERS_JSON"
echo "  PRODUCTION_EXPERIMENT    = $PRODUCTION_EXPERIMENT_DIR (read-only source)"
echo "  PRODUCTION_BUNDLE        = $PRODUCTION_BUNDLE (read-only)"
echo "  SCRATCH_EXPERIMENT_DIR   = $SCRATCH_EXPERIMENT_DIR"
echo "  LOMO_EXPERIMENTS_CONFIG  = $EXPERIMENTS_CONFIG"
echo "  RUN_DIR                  = $RUN_DIR"
echo ""

# ------------------------------------------------------------------------------
stage_start "PHASE 0 SETUP"
echo "Building isolated scratch eval dirs (trackpy joint buds + frozen segmentation)..."
SETUP_ARGS=(
  --best-winners-json "$BEST_WINNERS_JSON"
  --scratch-experiment-dir "$SCRATCH_EXPERIMENT_DIR"
  --overlay-config-dir "$OVERLAY_CONFIG_DIR"
)
for cfg in "${BASE_CONFIG_FILES[@]}"; do
  SETUP_ARGS+=(--movie-config "$cfg")
done
python -m pipeline.experiments.tap_residual_sweep.apply_trackpy_winner "${SETUP_ARGS[@]}" | tee "$RUN_DIR/setup_summary.json"

CONFIG_FILES=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CONFIG_FILES+=("$line")
done < <(find "$OVERLAY_CONFIG_DIR" -maxdepth 1 -name '*.tap_v2_joint.yaml' | sort)
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_CONFIG_LIST"
echo "Overlay configs (${#CONFIG_FILES[@]}):"
printf '  %s\n' "${CONFIG_FILES[@]}"
stage_done "PHASE 0 SETUP"

invalidate_scratch_lineage() {
  python - <<PY
import json
from pathlib import Path
from pipeline.experiments.tap_residual_sweep.apply_trackpy_winner import invalidate_lineage_outputs

setup = json.loads(Path(r"$SCRATCH_EXPERIMENT_DIR/tap_v2_joint_setup.json").read_text(encoding="utf-8"))
for movie in setup.get("movies", []):
    eval_dir = Path(movie["scratch_eval_dir"])
    removed = invalidate_lineage_outputs(eval_dir)
    print(f"Invalidated {eval_dir.name}: {removed or '(none)'}")
PY
}

copy_step8_to_results() {
  local RESULT_SUBDIR="$1"
  local CONFIG_FILE="$2"
  local DST_ROOT="$RUN_DIR/results/${RESULT_SUBDIR}"
  python - <<PY
import os
from pathlib import Path
from pipeline.config import load_yaml_config
from pipeline.experiments.tap_residual_sweep.apply_trackpy_winner import invalidate_lineage_outputs

cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
input_stem = Path(str(cfg["input_data"])).stem.replace(".", "_")
exp_dir = Path(os.path.expandvars(str((cfg.get("tarrow") or {})["experiment_dir"])))
eval_dir = exp_dir / f"eval_{input_stem}"
src = None
for candidate in (eval_dir / "step8_validation", eval_dir / "step8_mother_ranker_validation"):
    if candidate.is_dir():
        src = candidate
        break
if src is None:
    raise FileNotFoundError(f"No Step 8 output under {eval_dir}")
dst = Path(r"$DST_ROOT") / f"eval_{input_stem}"
dst.mkdir(parents=True, exist_ok=True)
for path in src.iterdir():
    if path.is_file():
        (dst / path.name).write_bytes(path.read_bytes())
print(f"Copied Step 8: {src} -> {dst}")
PY
}

# ------------------------------------------------------------------------------
if should_run infer; then
  stage_start "TEST B INFER"
  echo "TEST B: existing production bundle + fresh candidate features + main_lineage_assignment"
  echo "Bundle (read-only): $PRODUCTION_BUNDLE"
  invalidate_scratch_lineage

  infer_total=${#CONFIG_FILES[@]}
  infer_idx=0
  for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    infer_idx=$((infer_idx + 1))
    echo "[Progress][Infer] $(( infer_idx * 100 / infer_total ))% (${infer_idx}/${infer_total})"
    BASENAME=$(basename "$CONFIG_FILE")
    INFER_CFG="$RUN_DIR/infer_configs/${BASENAME%.yaml}.infer.yaml"
    mkdir -p "$RUN_DIR/infer_configs"

    python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CFG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = dict(cfg.get("lineage") or {})
lineage["mother_model_type"] = "pairwise_logreg"
lineage["model_bundle_path"] = str(Path(r"$PRODUCTION_BUNDLE").resolve())
lineage["pretrained_bundles_dir"] = None
cfg["lineage"] = lineage
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Wrote inference config: {dst}")
PY

    echo "  [1/2] build_feature_tables_from_config (unlabelled preflight)"
    python - <<PY
import json
import os
from pathlib import Path
import pandas as pd
from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.validation_paths import resolve_centroid_anchor_training_csv

config_path = Path(r"$INFER_CFG")
cfg = load_pipeline_config(config_path)
exp_dir = Path(os.path.expandvars(str(cfg.tarrow.experiment_dir)))
input_stem = Path(os.path.expandvars(str(cfg.input_data))).stem.replace(".", "_")
eval_dir = exp_dir / f"eval_{input_stem}"
lineage_dir = eval_dir / "lineages"
lineage_dir.mkdir(parents=True, exist_ok=True)

def _expand(p):
    return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))

image_movie = _expand(cfg.input_data_segmentation or cfg.input_data)
movie_cfg = {
    "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
    "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
    "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
    "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
    "image_movie_tif": image_movie,
}
for key, path in movie_cfg.items():
    if path and not Path(path).exists():
        raise FileNotFoundError(f"Missing {key}={path}")

exp_cfg = {
    "seed": cfg.seed,
    "manual_event_col": "event_id",
    "manual_mother_col": "manual_mother_cell_id",
    "manual_duplicate_keep": "last",
    "image_channel_index": int(cfg.lineage.mother_image_channel_index),
    "raw_movies": {input_stem: movie_cfg},
    "candidate_generation": {
        "mode": str(cfg.lineage.candidate_generation_mode),
        "max_candidates": int(cfg.lineage.max_final_candidates),
        "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
        "candidate_frame_pad": int(cfg.lineage.candidate_frame_pad),
        "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": int(cfg.lineage.mother_candidate_band_dilation_cap_iters),
        "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
    },
    "feature_build": {"drop_missing_manual_candidates": False, "verbose_candidate_recall": True},
    "interpretable_features": {"force_include_manual_mother": False},
}
features_df = iv2.build_feature_tables_from_config(exp_cfg, movies=[input_stem])
features_df.to_csv(lineage_dir / "interpretable_candidates_unlabelled.csv", index=False)
step6_cache = lineage_dir / "run_config.yaml"
if step6_cache.exists():
    step6_cache.unlink()
summary = {"movie": input_stem, "n_rows": int(len(features_df)), "anchors": str(resolve_centroid_anchor_training_csv(eval_dir))}
(lineage_dir / "candidate_generation_preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

    echo "  [2/2] python -m pipeline.main_lineage_assignment"
    EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
print((load_yaml_config(Path(r"$INFER_CFG")).get("tarrow") or {})["experiment_dir"])
PY
)
    python -m pipeline.main_lineage_assignment --config "$INFER_CFG" --experiment-dir "$EXPERIMENT_DIR"
    copy_step8_to_results "infer" "$CONFIG_FILE"
  done

  echo ""
  echo "TEST B Step 8 summary:"
  python "$WORK_DIR/scripts/print_step8_validation_tables.py" "$ACTIVE_CONFIG_LIST" || true
  stage_done "TEST B INFER"
fi

# ------------------------------------------------------------------------------
if should_run lomo; then
  stage_start "TEST A LOMO MANIFEST"
  invalidate_scratch_lineage
  python - <<PY
import json
import os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config
from pipeline.lineages import build_lineage_event_skeleton, assign_daughters

experiments_config_path = Path(r"$EXPERIMENTS_CONFIG")
manifest_path = Path(r"$MANIFEST_PATH")
run_dir = Path(r"$RUN_DIR")
config_files = [Path(line.strip()) for line in Path(r"$ACTIVE_CONFIG_LIST").read_text(encoding="utf-8").splitlines() if line.strip()]
exp_cfg = json.loads(experiments_config_path.read_text(encoding="utf-8"))
candidate_defaults = exp_cfg.get("candidate_generation", {}) or {}
movies_manifest = {}
parent_events_dir = run_dir / "parent_events_with_daughters"
parent_events_dir.mkdir(parents=True, exist_ok=True)

for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    movie_name = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
    experiment_dir = os.path.expanduser(os.path.expandvars(str((cfg.get("tarrow") or {})["experiment_dir"])))
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"
    image_movie_tif = cfg.get("input_data_segmentation") or cfg.get("input_data")
    if image_movie_tif:
        image_movie_tif = os.path.expanduser(os.path.expandvars(str(image_movie_tif)))

    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
    for required in [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz]:
        if not required.exists():
            raise FileNotFoundError(f"Missing artifact: {required}")

    lineage_cfg = cfg.get("lineage", {}) or {}
    parent_df = build_lineage_event_skeleton(str(bud_regions_csv), lineage_col="lineage_id")
    daughter_df = assign_daughters(
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        parent_df=parent_df,
        output_csv=None,
        daughter_future_frames=int(lineage_cfg.get("daughter_future_frames", 5)),
        daughter_max_frame_offset=int(lineage_cfg.get("daughter_max_frame_offset", 6)),
        daughter_max_bbox_dist=float(lineage_cfg.get("daughter_max_bbox_dist", 30.0)),
        daughter_k_nearest=int(lineage_cfg.get("daughter_k_nearest", 12)),
        daughter_max_centroid_dist=float(lineage_cfg.get("daughter_max_centroid_dist", 50.0)),
        daughter_max_final_candidates=int(lineage_cfg.get("daughter_max_final_candidates", 6)),
        min_mean_overlap=float(lineage_cfg.get("min_mean_overlap", 0.15)),
        min_max_overlap=float(lineage_cfg.get("min_max_overlap", 0.30)),
        max_mean_boundary_dist=float(lineage_cfg.get("max_mean_boundary_dist", 15.0)),
        exclusive_daughter_assignment=bool(lineage_cfg.get("exclusive_daughter_assignment", True)),
    )
    parent_events_csv = parent_events_dir / f"{movie_name}_parent_events_with_daughters.csv"
    daughter_df.to_csv(parent_events_csv, index=False)
    movies_manifest[movie_name] = {
        "movie": movie_name,
        "input_stem": input_stem,
        "experiment_dir": str(experiment_dir),
        "eval_dir": str(eval_dir),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "parent_events_csv": str(parent_events_csv),
        "image_movie_tif": str(image_movie_tif),
        **candidate_defaults,
    }

manifest_path.write_text(json.dumps({"movies": movies_manifest}, indent=2, sort_keys=True), encoding="utf-8")
print(f"Wrote manifest: {manifest_path} ({len(movies_manifest)} movies)")
PY
  stage_done "TEST A LOMO MANIFEST"

  stage_start "TEST A LOMO FEATURES"
  OUTPUT_ROOT=$(python - <<PY
import json, os
from pathlib import Path
cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
out = Path(os.path.expanduser(os.path.expandvars(str(cfg.get("output_dir")))))
scratch = Path(r"$SCRATCH_ROOT")
print(str(out if out.is_absolute() else scratch / out))
PY
)
  CANDIDATES_CSV="$OUTPUT_ROOT/interpretable_candidates.csv"
  CANDIDATES_LABELLED_CSV="$OUTPUT_ROOT/interpretable_candidates_anchor_labelled.csv"
  mkdir -p "$OUTPUT_ROOT"

  python - <<PY
import json
import os
from pathlib import Path
from pipeline.lineages.mother_assignment.features.interpretable_v2 import build_feature_tables_from_config

manifest = json.loads(Path(r"$MANIFEST_PATH").read_text(encoding="utf-8"))
exp_cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
movies = manifest.get("movies", {})
raw_movies = {}
for movie, entry in movies.items():
    raw_movies[movie] = {
        "eval_dir": entry.get("eval_dir"),
        "bud_regions_csv": entry["bud_regions_csv"],
        "bud_masks_npz": entry["bud_masks_npz"],
        "cell_regions_csv": entry["cell_regions_csv"],
        "cell_masks_npz": entry["cell_masks_npz"],
        "image_movie_tif": entry["image_movie_tif"],
    }
exp_cfg["raw_movies"] = raw_movies
features_cfg_path = Path(r"$FEATURES_CONFIG_JSON")
features_cfg_path.write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")
table = build_feature_tables_from_config(exp_cfg)
candidates_csv = Path(r"$CANDIDATES_CSV")
candidates_csv.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(candidates_csv, index=False)
print(f"Wrote features config: {features_cfg_path}")
print(f"Wrote candidate features: {candidates_csv} ({len(table)} rows)")
PY

  if [[ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]]; then
    python -m mother_assignment.features.apply_centroid_anchor_labels_batch \
      --config "$FEATURES_CONFIG_JSON" \
      --manifest "$MANIFEST_PATH" \
      --candidates "$CANDIDATES_CSV" \
      --out "$CANDIDATES_LABELLED_CSV"
    CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
  fi
  stage_done "TEST A LOMO FEATURES"

  stage_start "TEST A LOMO TRAIN"
  SEED=$(python - <<PY
import json
from pathlib import Path
print(int(json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text())["seed"]))
PY
)
  UNSUP_OUTPUT_DIR="$OUTPUT_ROOT/pairwise_logreg_lomo"
  # thesis_final_13: raw columns; pairwise trains with normalized policy.
  python -m mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model pairwise_logreg \
    --feature-set thesis_final_13 \
    --candidate-filter none \
    --out "$UNSUP_OUTPUT_DIR" \
    --seed "$SEED"
  echo "LOMO bundle: $UNSUP_OUTPUT_DIR/model_bundle.joblib"
  stage_done "TEST A LOMO TRAIN"

  stage_start "TEST A LOMO STEP6-8"
  MODEL_BUNDLE="$UNSUP_OUTPUT_DIR/model_bundle.joblib"
  lomo_total=${#CONFIG_FILES[@]}
  lomo_idx=0
  for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    lomo_idx=$((lomo_idx + 1))
    echo "[Progress][LOMO Step6-8] $(( lomo_idx * 100 / lomo_total ))% (${lomo_idx}/${lomo_total})"
    BASENAME=$(basename "$CONFIG_FILE")
    LOMO_CFG="$RUN_DIR/lomo_configs/${BASENAME%.yaml}.lomo.yaml"
    mkdir -p "$RUN_DIR/lomo_configs"
    python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$LOMO_CFG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = dict(cfg.get("lineage") or {})
lineage["mother_model_type"] = "pairwise_logreg"
lineage["pretrained_bundles_dir"] = str(Path(r"$OUTPUT_ROOT").resolve())
lineage["model_bundle_path"] = None
cfg["lineage"] = lineage
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Wrote LOMO inference config: {dst}")
PY
    EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
print((load_yaml_config(Path(r"$LOMO_CFG")).get("tarrow") or {})["experiment_dir"])
PY
)
    python -m pipeline.main_lineage_assignment --config "$LOMO_CFG" --experiment-dir "$EXPERIMENT_DIR"
    copy_step8_to_results "lomo" "$CONFIG_FILE"
  done
  stage_done "TEST A LOMO STEP6-8"
fi

# ------------------------------------------------------------------------------
echo ""
echo "================================================================================"
echo "FINAL SUMMARY"
echo "================================================================================"
echo "Completed: $(date)"
echo "TEST mode: $TEST"
echo ""
echo "Scratch experiment (isolated, production untouched):"
echo "  $SCRATCH_EXPERIMENT_DIR"
echo "  Setup metadata: $SCRATCH_EXPERIMENT_DIR/tap_v2_joint_setup.json"
echo ""
if should_run infer; then
  echo "TEST B (existing bundle) Step 8 copies:"
  echo "  $RUN_DIR/results/infer/"
  ls -la "$RUN_DIR/results/infer/" 2>/dev/null || true
fi
if should_run lomo; then
  echo "TEST A (LOMO thesis_final_13) outputs:"
  echo "  Candidates: $OUTPUT_ROOT/interpretable_candidates*.csv"
  echo "  LOMO bundle: $OUTPUT_ROOT/pairwise_logreg_lomo/model_bundle.joblib"
  echo "  Step 8 copies: $RUN_DIR/results/lomo/"
  ls -la "$RUN_DIR/results/lomo/" 2>/dev/null || true
fi
echo ""
echo "Production paths NOT modified (read-only sources):"
echo "  $PRODUCTION_EXPERIMENT_DIR/eval_mov*/segmentation/"
echo "  $PRODUCTION_BUNDLE"
echo ""
echo "Full log:"
echo "  ${SCRATCH_ROOT}/slurm_logs/${SLURM_JOB_NAME:-tap_v2_lomo}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
