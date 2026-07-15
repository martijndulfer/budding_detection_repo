#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --mem=128gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=thesis_interp_ma
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# SLURM job: interpretable mother-assignment thesis experiment suite
# ==============================================================================
#
# What this script does
# ---------------------
# 1) Builds interpretable candidate features from existing pipeline artifacts.
# 2) Trains pairwise_logreg + logreg_classifier model bundles.
# 3) Runs stable_v3 validation matrix with resolved per-run config paths.
#
# Usage
# -----
#   sbatch scripts/slurm_run_thesis_experiments_both_models.sh [EXPERIMENTS_CONFIG] [DELTA_PATTERN] [MOV_SUFFIX]
#
# Examples
# --------
#   sbatch scripts/slurm_run_thesis_experiments_both_models.sh
#   sbatch scripts/slurm_run_thesis_experiments_both_models.sh pipeline/lineages/mother_assignment/experiments_config.json delta_1
#
# Inputs
# ------
# - Experiments config JSON (default under pipeline/lineages/...).
# - Validation matrix YAML:
#   pipeline/lineages/mother_assignment/experiments/stable_v3_validation_matrix.yaml
# - Per-movie pipeline configs:
#   configs/pipeline_config_<DELTA_PATTERN>_mov{1..6}<MOV_SUFFIX>.yaml
#
# Environment overrides
# ---------------------
#   USE_CENTROID_ANCHOR_LABELS=1
#   CENTROID_ANCHORS_CSV=/path/to/shared_anchor.csv
#
# Outputs
# -------
# - Candidates + bundles + validation outputs under resolved experiments output_dir.
# - Run metadata under:
#   /scratch/$USER/runtime_data/yeast/tmp/thesis_interp_ma_<jobid>/
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/thesis_interp_ma_<jobid>.log
# ==============================================================================

set -u
exec 2>&1

echo "================================================================================"
echo "THESIS EXPERIMENT SUITE (INTERPRETABLE MOTHER ASSIGNMENT)"
echo "================================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"
echo ""

echo "Loading modules..."
module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0
echo ""

echo "Activating virtual environment..."
source /scratch/$USER/venv/budding_detection/bin/activate
which python
python --version
echo ""

WORK_DIR=$HOME/budding_detection
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

EXPERIMENTS_CONFIG=${1:-"$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config.json"}
DELTA_PATTERN=${2:-delta_1}
MOV_SUFFIX=${3:-""}
USE_CENTROID_ANCHOR_LABELS=${USE_CENTROID_ANCHOR_LABELS:-1}
CENTROID_ANCHORS_CSV=${CENTROID_ANCHORS_CSV:-""}
SCRATCH_ROOT="/scratch/$USER/runtime_data/yeast"
RUN_DIR="$SCRATCH_ROOT/tmp/thesis_interp_ma_${SLURM_JOB_ID:-local_$$}"
RESOLVED_CONFIG="$RUN_DIR/experiments_config_resolved.json"
RESOLVED_MATRIX="$RUN_DIR/stable_v3_validation_matrix.yaml"
VALIDATION_MATRIX="$WORK_DIR/pipeline/lineages/mother_assignment/experiments/stable_v3_validation_matrix.yaml"

mkdir -p "$RUN_DIR"

if [ ! -f "$EXPERIMENTS_CONFIG" ]; then
    echo "ERROR: experiments config not found: $EXPERIMENTS_CONFIG"
    exit 1
fi
if [ ! -f "$VALIDATION_MATRIX" ]; then
    echo "ERROR: validation matrix not found: $VALIDATION_MATRIX"
    exit 1
fi

echo "Using parameters:"
echo "  EXPERIMENTS_CONFIG = $EXPERIMENTS_CONFIG"
echo "  DELTA_PATTERN      = $DELTA_PATTERN"
echo "  MOV_SUFFIX         = $MOV_SUFFIX"
echo "  USE_CENTROID_ANCHOR_LABELS = $USE_CENTROID_ANCHOR_LABELS"
echo "  CENTROID_ANCHORS_CSV       = ${CENTROID_ANCHORS_CSV:-<per-movie eval validation>}"
echo "  RUN_DIR            = $RUN_DIR"
echo ""

ALL_THESIS_CONFIGS=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
CFG_FILES=()
for c in "${ALL_THESIS_CONFIGS[@]}"; do
    if [ -f "$c" ]; then
        CFG_FILES+=("$c")
        echo "  ✓ Pipeline config: $c"
    else
        echo "  (skip) missing pipeline config: $c"
    fi
done
echo ""

if [ "${#CFG_FILES[@]}" -eq 0 ]; then
    echo "ERROR: No pipeline_config_* yaml files found for DELTA_PATTERN=$DELTA_PATTERN MOV_SUFFIX=$MOV_SUFFIX"
    exit 1
fi
if [ "${#CFG_FILES[@]}" -lt 2 ]; then
    echo "ERROR: At least 2 movies are required for LOMO validation; found ${#CFG_FILES[@]} pipeline config(s)."
    exit 1
fi

THESIS_ACTIVE_CONFIG_LIST="$RUN_DIR/thesis_active_pipeline_configs.txt"
printf '%s\n' "${CFG_FILES[@]}" > "$THESIS_ACTIVE_CONFIG_LIST"
export THESIS_ACTIVE_CONFIG_LIST

BASE_OUTPUT_DIR=$(python - <<PY
import json
import os
from pathlib import Path
p = Path(r"$EXPERIMENTS_CONFIG")
cfg = json.loads(p.read_text(encoding="utf-8"))
raw = cfg.get("output_dir", "results/thesis_experiments")
scratch_root = Path(r"$SCRATCH_ROOT")
out_path = Path(os.path.expanduser(os.path.expandvars(str(raw))))
if out_path.is_absolute():
    if str(out_path).startswith(str(scratch_root)):
        resolved = out_path
    else:
        resolved = scratch_root / out_path.name
else:
    resolved = scratch_root / out_path
print(str(resolved))
PY
)
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not parse output_dir from $EXPERIMENTS_CONFIG"
    exit $EXIT_CODE
fi

CANDIDATES_CSV="$BASE_OUTPUT_DIR/interpretable_candidates.csv"
CANDIDATES_LABELLED_CSV="$BASE_OUTPUT_DIR/interpretable_candidates_anchor_labelled.csv"
FEATURES_OUT="$BASE_OUTPUT_DIR/interpretable_features_v3"
VALIDATION_OUT="$BASE_OUTPUT_DIR/stable_v3_validation"

echo "Preparing resolved experiments config and raw_movies paths..."
python - <<PY
import json
import os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config
from pipeline.lineages import build_lineage_event_skeleton, assign_daughters

src = Path(r"$EXPERIMENTS_CONFIG")
dst = Path(r"$RESOLVED_CONFIG")
cfg = json.loads(src.read_text(encoding="utf-8"))
scratch_root = Path(r"$SCRATCH_ROOT")
base_out = Path(r"$BASE_OUTPUT_DIR")
base_out.mkdir(parents=True, exist_ok=True)
cfg["output_dir"] = str(base_out)

use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    section = cfg.setdefault("centroid_anchor_labelling", {})
    section["shared_anchors_csv"] = shared_anchors

config_list_path = Path(os.environ["THESIS_ACTIVE_CONFIG_LIST"])
cfg_files = [
    Path(line.strip())
    for line in config_list_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

candidate_defaults = cfg.get("candidate_generation", {}) or {}
raw_movies = {}
parent_events_dir = Path(r"$RUN_DIR") / "parent_events_with_daughters"
parent_events_dir.mkdir(parents=True, exist_ok=True)

for cfg_path in cfg_files:
    movie_cfg = load_yaml_config(cfg_path)
    input_data = os.path.expanduser(os.path.expandvars(str(movie_cfg.get("input_data") or "")))
    input_data_seg = os.path.expanduser(
        os.path.expandvars(str(movie_cfg.get("input_data_segmentation") or input_data))
    )
    base_output_dir = os.path.expanduser(os.path.expandvars(str(movie_cfg.get("base_output_dir") or "")))
    experiment_dir = os.path.expanduser(
        os.path.expandvars(str((movie_cfg.get("tarrow") or {}).get("experiment_dir") or ""))
    )
    if not experiment_dir:
        raise ValueError(f"tarrow.experiment_dir missing in {cfg_path}")

    input_stem = Path(input_data).stem.replace(".", "_")
    movie_name = input_stem
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"

    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"

    lineage_cfg = movie_cfg.get("lineage", {}) or {}
    mother_image_movie = lineage_cfg.get("mother_image_movie")
    image_movie_tif = os.path.expanduser(os.path.expandvars(str(mother_image_movie or input_data_seg)))

    skeleton_df = build_lineage_event_skeleton(str(bud_regions_csv), lineage_col="lineage_id")
    daughter_df = assign_daughters(
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        parent_df=skeleton_df,
        output_csv=None,
        daughter_future_frames=int(lineage_cfg.get("daughter_future_frames", 8)),
        daughter_max_frame_offset=int(lineage_cfg.get("daughter_max_frame_offset", 10)),
        daughter_max_bbox_dist=float(lineage_cfg.get("daughter_max_bbox_dist", 45.0)),
        daughter_k_nearest=int(lineage_cfg.get("daughter_k_nearest", 16)),
        daughter_max_centroid_dist=float(lineage_cfg.get("daughter_max_centroid_dist", 80.0)),
        daughter_max_final_candidates=int(lineage_cfg.get("daughter_max_final_candidates", 10)),
        min_mean_overlap=float(lineage_cfg.get("min_mean_overlap", 0.05)),
        min_max_overlap=float(lineage_cfg.get("min_max_overlap", 0.10)),
        max_mean_boundary_dist=float(lineage_cfg.get("max_mean_boundary_dist", 25.0)),
        exclusive_daughter_assignment=bool(lineage_cfg.get("exclusive_daughter_assignment", True)),
    )
    parent_events_csv = parent_events_dir / f"{movie_name}_parent_events_with_daughters.csv"
    daughter_df.to_csv(parent_events_csv, index=False)

    raw_movies[movie_name] = {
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
            raise FileNotFoundError(
                f"Missing required ROI anchor CSV for {movie_name}: {manual_csv}"
            )
        raw_movies[movie_name]["manual_csv"] = str(manual_csv)
    raw_movies[movie_name].update(candidate_defaults)

cfg["raw_movies"] = raw_movies
dst.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print(f"Wrote resolved config: {dst}")
print("Movies:", ", ".join(sorted(raw_movies.keys())))
PY
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not write resolved experiments config"
    exit $EXIT_CODE
fi

run_module() {
    local module_name="$1"
    shift
    echo "--------------------------------------------------------------------------------"
    echo "Running: python -m $module_name $*"
    echo "--------------------------------------------------------------------------------"
    python -m "$module_name" "$@"
    local exit_code=$?
    if [ $exit_code -ne 0 ]; then
        echo "✗ FAILED: module $module_name exited with code $exit_code"
        exit $exit_code
    fi
    echo "✓ Finished: $module_name"
    echo ""
}

START_TIME=$(date +%s)
TOTAL_STAGE_COUNT=3
if [ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]; then
    TOTAL_STAGE_COUNT=$((TOTAL_STAGE_COUNT + 1))
fi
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

stage_start "PHASE 1"
echo "================================================================================"
echo "PHASE 1: BUILD INTERPRETABLE CANDIDATE FEATURES"
echo "================================================================================"
python - <<PY
import json
from pathlib import Path
from pipeline.lineages.mother_assignment.features.interpretable_v2 import build_feature_tables_from_config

cfg = json.loads(Path(r"$RESOLVED_CONFIG").read_text(encoding="utf-8"))
table = build_feature_tables_from_config(cfg)
out = Path(r"$FEATURES_OUT")
out.mkdir(parents=True, exist_ok=True)
candidates_csv = Path(r"$CANDIDATES_CSV")
table.to_csv(candidates_csv, index=False)
print(f"Wrote candidate table: {candidates_csv} ({len(table)} rows)")
PY
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: interpretable feature extraction failed"
    exit $EXIT_CODE
fi
stage_finish "PHASE 1"

if [ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]; then
    stage_start "PHASE 1b"
    echo "================================================================================"
    echo "PHASE 1b: APPLY CENTROID ANCHOR LABELS TO CANDIDATE TABLE"
    echo "================================================================================"
    ANCHOR_LABEL_ARGS=(
        --config "$RESOLVED_CONFIG"
        --candidates "$CANDIDATES_CSV"
        --out "$CANDIDATES_LABELLED_CSV"
    )
    if [ -n "$CENTROID_ANCHORS_CSV" ]; then
        ANCHOR_LABEL_ARGS+=(--shared-anchors "$CENTROID_ANCHORS_CSV")
    fi
    run_module mother_assignment.features.apply_centroid_anchor_labels_batch "${ANCHOR_LABEL_ARGS[@]}"
    CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
    stage_finish "PHASE 1b"
else
    echo "[Progress][Stage] SKIP PHASE 1b (centroid anchor labelling disabled)"
fi

stage_start "PHASE 2"
echo "================================================================================"
echo "PHASE 2: TRAIN BASE RANKER BUNDLES"
echo "================================================================================"
# thesis_final_13 pairwise: trained on normalized policy (see mother_assignment.models.train).
run_module mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model pairwise_logreg \
    --feature-set thesis_final_13 \
    --candidate-filter none \
    --out "$BASE_OUTPUT_DIR/pairwise_logreg"

run_module mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model logreg_classifier \
    --feature-set full_v2 \
    --candidate-filter none \
    --out "$BASE_OUTPUT_DIR/logreg_classifier"
stage_finish "PHASE 2"

python - <<PY
from pathlib import Path
try:
    import yaml
except Exception as exc:
    raise RuntimeError("PyYAML is required to patch validation matrix paths") from exc

src = Path(r"$VALIDATION_MATRIX")
dst = Path(r"$RESOLVED_MATRIX")
matrix = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
matrix["base_config"] = r"$RESOLVED_CONFIG"
matrix["candidates_v3"] = r"$CANDIDATES_CSV"
matrix["output_root"] = r"$VALIDATION_OUT"
dst.write_text(yaml.safe_dump(matrix, sort_keys=False), encoding="utf-8")
print(f"Wrote resolved validation matrix: {dst}")
PY
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not write resolved validation matrix"
    exit $EXIT_CODE
fi

stage_start "PHASE 3"
echo "================================================================================"
echo "PHASE 3: RUN THESIS VALIDATION MATRIX"
echo "================================================================================"
run_module mother_assignment.experiments.run_matrix \
    --matrix "$RESOLVED_MATRIX"
stage_finish "PHASE 3"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo "================================================================================"
echo "✓ SUCCESS: Interpretable mother-assignment thesis suite completed."
echo "Elapsed time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo ""
echo "Outputs:"
echo "  Candidate table:     $CANDIDATES_CSV"
echo "  Pairwise bundle:   $BASE_OUTPUT_DIR/pairwise_logreg/model_bundle.joblib"
echo "  Logreg bundle:     $BASE_OUTPUT_DIR/logreg_classifier/model_bundle.joblib"
echo "  Validation matrix: $VALIDATION_OUT"
echo ""
echo "Run metadata:"
echo "  Temp run dir: $RUN_DIR"
echo "  Log file: /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
echo "================================================================================"

exit 0
