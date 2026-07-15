#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=8
#SBATCH --job-name=bio_lomo_mov16
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# LOMO training on thesis bio feature sets (mov1-6, skip bud/seg reruns)
# ==============================================================================
#
# Skips budding annotation + cell segmentation reruns. Requires existing
# eval_mov*/ annotations + segmentation artifacts for mov1..mov6.
#
# Trains leave-one-movie-out rankers for:
#   - pairwise_logreg
#   - linear_svm
#
# On feature sets:
#   - thesis_final_13
#   - bio_minimal_5
#   - bio_core_8
#   - bio_core_10_with_deformation
#
# Writes combined tables assessing:
#   1) per-feature biological distinctiveness (feature validity)
#   2) LOMO ranking performance (overall + per held-out movie)
#
# Usage:
#   sbatch scripts/slurm_lomo_bio_feature_sets_mov16.sh
#   sbatch scripts/slurm_lomo_bio_feature_sets_mov16.sh delta_1
#   RUN_NAME=bio_lomo_thesis sbatch scripts/slurm_lomo_bio_feature_sets_mov16.sh delta_1
#
# Environment overrides:
#   SKIP_PHASE1=1            default; verify existing step 1-5 artifacts only
#   SKIP_CANDIDATE_REBUILD=0 rebuild candidate table from manifest (default)
#   SKIP_CANDIDATE_REBUILD=1 reuse OUTPUT_ROOT/interpretable_candidates_anchor_labelled.csv
#   REUSE_CANDIDATES_LABELLED_CSV=...  copy labelled table from a prior run (implies skip rebuild)
#   FEATURE_SETS="bio_core_8 bio_robust_15 ..."  override feature-set list
#   RESUME_RUN_DIR=...       reuse manifest / prior run directory
#   USE_CENTROID_ANCHOR_LABELS=1
#   CENTROID_ANCHORS_CSV=...
#   EXPERIMENTS_CONFIG=...   default: experiments_config.json
#
# Outputs:
#   /scratch/$USER/runtime_data/yeast/experiments/<RUN_NAME>/
#     bio_minimal_5/{pairwise_logreg,linear_svm}/lomo_summary.csv
#     bio_core_8/...
#     bio_core_10_with_deformation/...
#     reports/BIO_FEATURE_LOMO_MATRIX.md
#     reports/combined_matrix.csv
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "BIO FEATURE-SET LOMO (MOV1-6, SKIP BUD/SEG RERUN)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
EXPERIMENTS_CONFIG="${EXPERIMENTS_CONFIG:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config.json}"
SKIP_PHASE1="${SKIP_PHASE1:-1}"
SKIP_CANDIDATE_REBUILD="${SKIP_CANDIDATE_REBUILD:-0}"
USE_CENTROID_ANCHOR_LABELS="${USE_CENTROID_ANCHOR_LABELS:-1}"
CENTROID_ANCHORS_CSV="${CENTROID_ANCHORS_CSV:-}"
RUN_NAME="${RUN_NAME:-bio_lomo_feature_sets_${SLURM_JOB_ID:-local_$$}}"
RUN_DIR="${RESUME_RUN_DIR:-$SCRATCH_ROOT/tmp/bio_lomo_feature_sets_${SLURM_JOB_ID:-local_$$}}"
OUTPUT_ROOT="$SCRATCH_ROOT/experiments/$RUN_NAME"
REPORT_DIR="$OUTPUT_ROOT/reports"
MANIFEST_PATH="$RUN_DIR/lomo_manifest.json"
FEATURES_CONFIG_JSON="$RUN_DIR/interpretable_features_config.json"
CANDIDATES_CSV="$OUTPUT_ROOT/interpretable_candidates.csv"
CANDIDATES_LABELLED_CSV="$OUTPUT_ROOT/interpretable_candidates_anchor_labelled.csv"
REUSE_CANDIDATES_LABELLED_CSV="${REUSE_CANDIDATES_LABELLED_CSV:-}"

DEFAULT_FEATURE_SETS=(thesis_final_13 bio_minimal_5 bio_core_8 bio_core_10_with_deformation)
if [[ -n "${FEATURE_SETS:-}" ]]; then
  # shellcheck disable=SC2206
  FEATURE_SETS_ARR=($FEATURE_SETS)
else
  FEATURE_SETS_ARR=("${DEFAULT_FEATURE_SETS[@]}")
fi
FEATURE_SETS=("${FEATURE_SETS_ARR[@]}")
MODELS=(pairwise_logreg linear_svm)

mkdir -p "$RUN_DIR" "$OUTPUT_ROOT" "$REPORT_DIR" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

ALL_MOVIE_CONFIGS=(
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)

CONFIG_FILES=()
for cfg in "${ALL_MOVIE_CONFIGS[@]}"; do
  if [[ -f "$cfg" ]]; then
    CONFIG_FILES+=("$cfg")
    echo "  ✓ Pipeline config: $cfg"
  else
    echo "  (skip) missing pipeline config: $cfg"
  fi
done

if [[ ${#CONFIG_FILES[@]} -lt 2 ]]; then
  echo "ERROR: Need at least 2 movie configs for LOMO (found ${#CONFIG_FILES[@]})."
  exit 1
fi

ACTIVE_PIPELINE_CONFIG_LIST="$RUN_DIR/active_pipeline_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"
export ACTIVE_PIPELINE_CONFIG_LIST

SEED=$(python - <<PY
import json
from pathlib import Path
cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
print(int(cfg.get("seed", 7)))
PY
)

echo ""
echo "Using:"
echo "  DELTA_PATTERN          = $DELTA_PATTERN"
echo "  MOV_SUFFIX             = ${MOV_SUFFIX:-<empty>}"
echo "  OUTPUT_ROOT            = $OUTPUT_ROOT"
echo "  RUN_DIR                = $RUN_DIR"
echo "  SKIP_PHASE1            = $SKIP_PHASE1"
echo "  SKIP_CANDIDATE_REBUILD = $SKIP_CANDIDATE_REBUILD"
echo "  REUSE_CANDIDATES       = ${REUSE_CANDIDATES_LABELLED_CSV:-<none>}"
echo "  FEATURE_SETS           = ${FEATURE_SETS[*]}"
echo "  MODELS                 = ${MODELS[*]}"
echo "  SEED                   = $SEED"
echo ""

TOTAL_STAGE_COUNT=5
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

stage_start "PHASE 1 - Verify existing step 1-5 artifacts"
if [[ "$SKIP_PHASE1" == "1" ]]; then
  python - <<PY
import os
from pathlib import Path
from pipeline.config import load_yaml_config

config_files = [
    Path(line.strip())
    for line in Path(os.environ["ACTIVE_PIPELINE_CONFIG_LIST"]).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
missing = []
for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    experiment_dir = (cfg.get("tarrow") or {}).get("experiment_dir")
    if not input_data or not experiment_dir:
        raise ValueError(f"Missing input_data or tarrow.experiment_dir in {cfg_path}")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    eval_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir)))) / f"eval_{input_stem}"
    required = [
        eval_dir / "annotations" / "regions.csv",
        eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        eval_dir / "segmentation" / "regions.csv",
        eval_dir / "segmentation" / "cell_detection_masks.npz",
    ]
    for path in required:
        if not path.exists():
            missing.append(str(path))
if missing:
    raise SystemExit("Missing step 1-5 artifacts:\n  " + "\n  ".join(missing))
print(f"Verified step 1-5 artifacts for {len(config_files)} movie config(s)")
PY
else
  phase1_total=${#CONFIG_FILES[@]}
  phase1_idx=0
  for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    phase1_idx=$((phase1_idx + 1))
    echo "[Progress][Loop] $((phase1_idx * 100 / phase1_total))% complete (${phase1_idx}/${phase1_total} configs)"
    python -m pipeline.main_budding_segmentation --config "$CONFIG_FILE"
  done
fi
stage_finish "PHASE 1 - Verify existing step 1-5 artifacts"

stage_start "PHASE 2 - Build LOMO manifest"
python - <<PY
import json
import os
from pathlib import Path

from pipeline.config import load_yaml_config
from pipeline.lineages import assign_daughters, build_lineage_event_skeleton

experiments_config_path = Path(r"$EXPERIMENTS_CONFIG")
manifest_path = Path(r"$MANIFEST_PATH")
run_dir = Path(r"$RUN_DIR")
config_files = [
    Path(line.strip())
    for line in Path(os.environ["ACTIVE_PIPELINE_CONFIG_LIST"]).read_text(encoding="utf-8").splitlines()
    if line.strip()
]

with experiments_config_path.open("r", encoding="utf-8") as f:
    exp_cfg = json.load(f)
candidate_defaults = exp_cfg.get("candidate_generation", {}) or {}
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    section = exp_cfg.setdefault("centroid_anchor_labelling", {})
    section["shared_anchors_csv"] = shared_anchors

movies_manifest = {}
parent_events_dir = run_dir / "parent_events_with_daughters"
parent_events_dir.mkdir(parents=True, exist_ok=True)
for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    experiment_dir = (cfg.get("tarrow") or {}).get("experiment_dir")
    if not input_data or not experiment_dir:
        raise ValueError(f"Missing input_data or tarrow.experiment_dir in {cfg_path}")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    movie_name = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
    eval_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir)))) / f"eval_{input_stem}"
    image_movie_tif = cfg.get("input_data_segmentation") or cfg.get("input_data")
    if image_movie_tif is not None:
        image_movie_tif = os.path.expanduser(os.path.expandvars(str(image_movie_tif)))

    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
    for required in [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz]:
        if not required.exists():
            raise FileNotFoundError(f"Missing required artifact: {required}")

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

    movie_entry = {
        "movie": movie_name,
        "input_stem": input_stem,
        "experiment_dir": str(Path(os.path.expanduser(os.path.expandvars(str(experiment_dir))))),
        "eval_dir": str(eval_dir),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "parent_events_csv": str(parent_events_csv),
        "image_movie_tif": str(image_movie_tif),
    }
    if not use_centroid:
        manual_csv = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
        if not manual_csv.exists():
            raise FileNotFoundError(f"Missing ROI anchor CSV for {movie_name}: {manual_csv}")
        movie_entry["manual_csv"] = str(manual_csv)
    movie_entry.update(candidate_defaults)
    movies_manifest[movie_name] = movie_entry

manifest_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.write_text(json.dumps({"movies": movies_manifest}, indent=2, sort_keys=True), encoding="utf-8")
print(f"Wrote manifest: {manifest_path}")
print("Movies:", ", ".join(sorted(movies_manifest.keys())))
PY
stage_finish "PHASE 2 - Build LOMO manifest"

stage_start "PHASE 3 - Build labelled candidate feature table"
if [[ -n "$REUSE_CANDIDATES_LABELLED_CSV" && -f "$REUSE_CANDIDATES_LABELLED_CSV" ]]; then
  echo "Copying labelled candidates from prior run: $REUSE_CANDIDATES_LABELLED_CSV"
  cp "$REUSE_CANDIDATES_LABELLED_CSV" "$CANDIDATES_LABELLED_CSV"
  CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
elif [[ "$SKIP_CANDIDATE_REBUILD" == "1" && -f "$CANDIDATES_LABELLED_CSV" ]]; then
  echo "Reusing labelled candidates: $CANDIDATES_LABELLED_CSV"
  CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
else
  python - <<PY
import json
import os
from pathlib import Path

from pipeline.lineages.mother_assignment.features.interpretable_v2 import build_feature_tables_from_config

manifest = json.loads(Path(r"$MANIFEST_PATH").read_text(encoding="utf-8"))
exp_cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
movies = manifest.get("movies", {})
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    section = exp_cfg.setdefault("centroid_anchor_labelling", {})
    section["shared_anchors_csv"] = shared_anchors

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
    if not use_centroid and entry.get("manual_csv"):
        raw_movies[movie]["manual_csv"] = entry["manual_csv"]

exp_cfg["raw_movies"] = raw_movies
features_cfg_path = Path(r"$FEATURES_CONFIG_JSON")
features_cfg_path.parent.mkdir(parents=True, exist_ok=True)
features_cfg_path.write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")

table = build_feature_tables_from_config(exp_cfg)
candidates_csv = Path(r"$CANDIDATES_CSV")
candidates_csv.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(candidates_csv, index=False)
print(f"Wrote features config: {features_cfg_path}")
print(f"Wrote candidate features: {candidates_csv} ({len(table)} rows)")
PY

  if [[ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]]; then
    ANCHOR_LABEL_ARGS=(
      --config "$FEATURES_CONFIG_JSON"
      --manifest "$MANIFEST_PATH"
      --candidates "$CANDIDATES_CSV"
      --out "$CANDIDATES_LABELLED_CSV"
    )
    if [[ -n "$CENTROID_ANCHORS_CSV" ]]; then
      ANCHOR_LABEL_ARGS+=(--shared-anchors "$CENTROID_ANCHORS_CSV")
    fi
    python -m mother_assignment.features.apply_centroid_anchor_labels_batch "${ANCHOR_LABEL_ARGS[@]}"
    CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
  fi
fi
stage_finish "PHASE 3 - Build labelled candidate feature table"

stage_start "PHASE 4 - LOMO train + feature validity"
train_total=$((${#FEATURE_SETS[@]} * ${#MODELS[@]} + ${#FEATURE_SETS[@]}))
train_idx=0
for FEATURE_SET in "${FEATURE_SETS[@]}"; do
  VALIDITY_OUT="$OUTPUT_ROOT/$FEATURE_SET/feature_validity"
  train_idx=$((train_idx + 1))
  echo "[Progress][Loop] feature validity for ${FEATURE_SET} (${train_idx}/${train_total})"
  python - <<PY
from pathlib import Path

from mother_assignment.experiments.feature_validity import run
from mother_assignment.models.feature_sets import get_feature_set

run(
    candidates=Path(r"$CANDIDATES_CSV"),
    out=Path(r"$VALIDITY_OUT"),
    features=get_feature_set(r"$FEATURE_SET"),
    competitor_modes=["top_contact_other", "max_feature"],
    transform="auto",
)
PY

  for MODEL in "${MODELS[@]}"; do
    train_idx=$((train_idx + 1))
    MODEL_OUT="$OUTPUT_ROOT/$FEATURE_SET/$MODEL"
    echo "[Progress][Loop] LOMO ${FEATURE_SET} / ${MODEL} (${train_idx}/${train_total})"
    python -m mother_assignment.models.train \
      --candidates "$CANDIDATES_CSV" \
      --model "$MODEL" \
      --feature-set "$FEATURE_SET" \
      --candidate-filter none \
      --out "$MODEL_OUT" \
      --seed "$SEED"
  done
done
stage_finish "PHASE 4 - LOMO train + feature validity"

stage_start "PHASE 5 - Combined thesis tables"
SUMMARIZE_ARGS=(
  --run-root "$OUTPUT_ROOT"
  --out "$REPORT_DIR"
  --model pairwise_logreg
  --model linear_svm
)
for FEATURE_SET in "${FEATURE_SETS[@]}"; do
  SUMMARIZE_ARGS+=(--feature-set "$FEATURE_SET")
done
python -m mother_assignment.experiments.summarize_bio_lomo_matrix "${SUMMARIZE_ARGS[@]}"
stage_finish "PHASE 5 - Combined thesis tables"

echo ""
echo "================================================================================"
echo "DONE"
echo "Output root:"
echo "  $OUTPUT_ROOT"
echo ""
echo "Key reports:"
echo "  $REPORT_DIR/BIO_FEATURE_LOMO_MATRIX.md"
echo "  $REPORT_DIR/combined_matrix.csv"
echo "  $REPORT_DIR/feature_validity_detail.csv"
echo "  $REPORT_DIR/lomo_summary_all_movies.csv"
echo "  $REPORT_DIR/lomo_summary_by_movie.csv"
echo ""
echo "Per feature-set model summaries:"
for FEATURE_SET in "${FEATURE_SETS[@]}"; do
  for MODEL in "${MODELS[@]}"; do
    echo "  $OUTPUT_ROOT/$FEATURE_SET/$MODEL/lomo_summary.csv"
  done
done
echo "Finished: $(date)"
echo "================================================================================"
