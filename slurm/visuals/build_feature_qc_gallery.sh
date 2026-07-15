#!/usr/bin/env bash
#SBATCH --time=24:00:00
#SBATCH --mem=96gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=feature_qc_gallery
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Build thesis feature QC gallery (motion/neck/deformation/reach)
# ==============================================================================
#
# What this script does
# ---------------------
# 1) Builds (or reuses) interpretable candidate table for configured movies.
# 2) Restricts to thesis_final_13 (override with FEATURE_SET env var).
# 3) Selects good/average/bad examples for true_mother and non_mother.
# 4) Writes family-wise overlay panels + metadata under runtime_data experiments.
#
# Usage
# -----
#   sbatch scripts/slurm_build_feature_qc_gallery.sh [CONFIG_JSON] [RUN_NAME]
#
# Examples
# --------
#   sbatch scripts/slurm_build_feature_qc_gallery.sh
#   sbatch scripts/slurm_build_feature_qc_gallery.sh \
#     pipeline/lineages/mother_assignment/experiments_config_sweep_winner_lomo.json \
#     feature_qc_gallery_sweep_winner
#
# Inputs
# ------
# - Feature config JSON/YAML with raw_movies (default below).
#
# Environment overrides
# ---------------------
#   BUDDING_DETECTION_ROOT=/path/to/repo
#   REUSE_CANDIDATES_CSV=/path/to/interpretable_candidates.csv
#   MOVIES="mov1 mov2 mov3 mov4 mov5 mov6"   # optional subset
#   MAX_FEATURES_PER_FAMILY=0                # 0 means all features in FEATURE_SET
#   FEATURE_SET=thesis_final_13              # named set from feature_sets.py
#   FAMILIES="motion image_neck candidate_deformation reach"
#
# Outputs
# -------
# - /scratch/$USER/runtime_data/yeast/experiments/<RUN_NAME>/
#   - family/feature/class/slot/panel.png
#   - family/feature/class/slot/meta.json
#   - manifest/selected_examples.csv
#   - manifest/run_config.json
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/feature_qc_gallery_<jobid>.log
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "THESIS FEATURE QC GALLERY"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

CONFIG_PATH="${1:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config_sweep_winner_lomo.json}"
RUN_NAME="${2:-feature_qc_gallery_${SLURM_JOB_ID:-local_$$}}"
REUSE_CANDIDATES_CSV="${REUSE_CANDIDATES_CSV:-}"
MOVIES="${MOVIES:-}"
MAX_FEATURES_PER_FAMILY="${MAX_FEATURES_PER_FAMILY:-0}"
FEATURE_SET="${FEATURE_SET:-thesis_final_13}"
FAMILIES="${FAMILIES:-motion image_neck candidate_deformation reach}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"
MOV_SUFFIX="${MOV_SUFFIX:-}"
OUT_ROOT="/scratch/${USER}/runtime_data/yeast/experiments"
RUN_DIR="/scratch/${USER}/runtime_data/yeast/tmp/feature_qc_gallery_${SLURM_JOB_ID:-local_$$}"
RESOLVED_CONFIG="$RUN_DIR/feature_qc_gallery_config_resolved.json"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "ERROR: config not found: $CONFIG_PATH"
  exit 1
fi
mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"
mkdir -p "$RUN_DIR"

echo "Using:"
echo "  CONFIG_PATH = $CONFIG_PATH"
echo "  RUN_NAME    = $RUN_NAME"
echo "  OUT_ROOT    = $OUT_ROOT"
echo "  FAMILIES    = $FAMILIES"
echo "  MOVIES      = ${MOVIES:-<all from config>}"
echo "  REUSE_CSV   = ${REUSE_CANDIDATES_CSV:-<build candidates>}"
echo "  MAX_FEATURES_PER_FAMILY = $MAX_FEATURES_PER_FAMILY"
echo "  DELTA_PATTERN = $DELTA_PATTERN"
echo "  MOV_SUFFIX    = $MOV_SUFFIX"
echo "  RUN_DIR       = $RUN_DIR"
echo ""

ALL_MOVIE_CONFIGS=(
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
ACTIVE_PIPELINE_CONFIGS=()
for cfg in "${ALL_MOVIE_CONFIGS[@]}"; do
  if [[ -f "$cfg" ]]; then
    ACTIVE_PIPELINE_CONFIGS+=("$cfg")
  fi
done
ACTIVE_PIPELINE_CONFIG_LIST="$RUN_DIR/active_pipeline_configs.txt"
printf '%s\n' "${ACTIVE_PIPELINE_CONFIGS[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"
export ACTIVE_PIPELINE_CONFIG_LIST

TOTAL_STAGE_COUNT=3
COMPLETED_STAGE_COUNT=0
stage_start() {
  local stage_name="$1"
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
  echo "[Progress][Stage] START ${stage_name}"
}
stage_finish() {
  local stage_name="$1"
  COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Stage] DONE ${stage_name}"
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
}

stage_start "PHASE 0"
echo "================================================================================"
echo "PHASE 0: RESOLVE FEATURE CONFIG (AUTO-BUILD raw_movies IF NEEDED)"
echo "================================================================================"
python - <<PY
import json
import os
from pathlib import Path
from pipeline.config import load_pipeline_config

src = Path(r"$CONFIG_PATH")
dst = Path(r"$RESOLVED_CONFIG")
cfg = json.loads(src.read_text(encoding="utf-8"))
raw_movies = cfg.get("raw_movies") or {}
if raw_movies:
    dst.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Config already has raw_movies ({len(raw_movies)} movies).")
    print(f"Wrote resolved config: {dst}")
    raise SystemExit(0)

config_list_path = Path(os.environ["ACTIVE_PIPELINE_CONFIG_LIST"])
cfg_files = [
    Path(line.strip())
    for line in config_list_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if not cfg_files:
    raise SystemExit(
        "Provided feature config has empty raw_movies and no matching "
        "configs/pipeline_config_<DELTA_PATTERN>_mov*.yaml were found."
    )

candidate_defaults = cfg.get("candidate_generation", {}) or {}
resolved_movies = {}
requested_movies = {
    x.strip()
    for x in os.environ.get("MOVIES", "").split()
    if x.strip()
}
skipped = []
for movie_cfg_path in cfg_files:
    movie_cfg = load_pipeline_config(movie_cfg_path)
    input_data = os.path.expanduser(os.path.expandvars(str(movie_cfg.input_data or "")))
    input_data_seg = os.path.expanduser(
        os.path.expandvars(str(movie_cfg.input_data_segmentation or input_data))
    )
    experiment_dir = os.path.expanduser(
        os.path.expandvars(str(movie_cfg.tarrow.experiment_dir or ""))
    )
    if not experiment_dir:
        skipped.append(
            {
                "config": str(movie_cfg_path),
                "reason": "missing_tarrow_experiment_dir",
            }
        )
        continue

    input_stem = Path(input_data).stem.replace(".", "_")
    if requested_movies and input_stem not in requested_movies:
        continue
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"
    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
    manual_csv = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
    missing = [
        str(p)
        for p in [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz, manual_csv]
        if not p.exists()
    ]
    if missing:
        skipped.append(
            {
                "config": str(movie_cfg_path),
                "movie": input_stem,
                "reason": "missing_required_artifacts",
                "missing": missing,
            }
        )
        continue

    resolved_movies[input_stem] = {
        "eval_dir": str(eval_dir),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "image_movie_tif": str(input_data_seg),
        "manual_csv": str(manual_csv),
        **candidate_defaults,
    }

if requested_movies:
    unresolved = sorted(requested_movies - set(resolved_movies.keys()))
    for mv in unresolved:
        skipped.append(
            {
                "movie": mv,
                "reason": "requested_movie_not_resolved_or_missing_artifacts",
            }
        )

if not resolved_movies:
    details = {
        "requested_movies": sorted(requested_movies) if requested_movies else "<all>",
        "skipped": skipped,
    }
    raise SystemExit(
        "No movies with required step artifacts are available for feature QC.\n"
        + json.dumps(details, indent=2)
    )

cfg["raw_movies"] = resolved_movies
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print(f"Wrote resolved config: {dst}")
print("Movies:", ", ".join(sorted(resolved_movies.keys())))
if skipped:
    print("Skipped movies/configs:")
    print(json.dumps(skipped, indent=2))
    report = dst.parent / "feature_qc_skipped_movies.json"
    report.write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    print(f"Wrote skip report: {report}")
PY
stage_finish "PHASE 0"

stage_start "PHASE 1"
echo "================================================================================"
echo "PHASE 1: BUILD/SELECT FEATURE QC CASES + RENDER PANELS"
echo "================================================================================"

CMD=(
  python "scripts/lineage_experiments/build_feature_qc_gallery.py"
  --config "$RESOLVED_CONFIG"
  --out-root "$OUT_ROOT"
  --run-name "$RUN_NAME"
  --feature-set "$FEATURE_SET"
  --max-features-per-family "$MAX_FEATURES_PER_FAMILY"
)

if [[ -n "$REUSE_CANDIDATES_CSV" ]]; then
  CMD+=(--reuse-candidates-csv "$REUSE_CANDIDATES_CSV")
fi

if [[ -n "$MOVIES" ]]; then
  # shellcheck disable=SC2206
  MOVIE_ARGS=($MOVIES)
  CMD+=(--movies "${MOVIE_ARGS[@]}")
fi

if [[ -n "$FAMILIES" ]]; then
  # shellcheck disable=SC2206
  FAMILY_ARGS=($FAMILIES)
  CMD+=(--families "${FAMILY_ARGS[@]}")
fi

echo "Command:"
printf '  %q' "${CMD[@]}"
echo ""
"${CMD[@]}"

stage_finish "PHASE 1"

stage_start "PHASE 2"
echo "================================================================================"
echo "PHASE 2: WRITE OUTPUT SUMMARY"
echo "================================================================================"
echo "Output root:"
echo "  $OUT_ROOT/$RUN_NAME"
echo "Key manifest:"
echo "  $OUT_ROOT/$RUN_NAME/manifest/selected_examples.csv"
echo "Feature set:"
echo "  $FEATURE_SET"
stage_finish "PHASE 2"

echo ""
echo "Finished: $(date)"
echo "================================================================================"

