#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --mem=64gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=delta_infer
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# cpus-per-task should be >= MOVIE_PARALLEL_JOBS * stage1_parallel_workers (often 4 per movie).
# Example: 3 movies in parallel with 4 frame workers each → request at least 12 CPUs.
# Override: MOVIE_PARALLEL_JOBS=3 sbatch ...  (default: auto from SLURM_CPUS_PER_TASK / 4)
#
# Slurm forwards MOVIE_PARALLEL_JOBS from the submission environment, e.g.:
#   MOVIE_PARALLEL_JOBS=3 sbatch --cpus-per-task=12 scripts/slurm_run_all_per_movie_inference.sh delta_1

# ==============================================================================
# SLURM job: inference-only pipeline run (mov1..mov6)
# ==============================================================================
#
# What this script does
# ---------------------
# For each provided pipeline config (mov1..mov6), it writes a temporary
# “inference-only” YAML (sets `mode: inference`) and runs the pipeline using
# that YAML. This avoids running any training paths while keeping per-movie
# inputs unchanged.
#
# Usage
# -----
#   sbatch scripts/slurm_run_all_per_movie_inference.sh <DELTA_PATTERN> [MOV_SUFFIX]
#
# For clusters that disallow ``--gpus-per-node=0``, use the CPU-only wrapper
# (no GPU in the batch directives; it runs this script via bash):
#   sbatch scripts/slurm_run_all_per_movie_inference_cpu.sh <DELTA_PATTERN> [MOV_SUFFIX]
#
# Examples
# --------
#   sbatch scripts/slurm_run_all_per_movie_inference.sh delta_1
#   sbatch scripts/slurm_run_all_per_movie_inference.sh delta_4_8 _edges_found
#
# Inputs
# ------
# - configs/pipeline_config_<DELTA_PATTERN>_mov{1..6}<MOV_SUFFIX>.yaml
#
# Environment overrides
# ---------------------
#   MOVIE_PARALLEL_JOBS=3
#   BUDDING_DETECTION_ROOT=/path/to/repo
#
# Output location
# ---------------
# Determined by each YAML’s `base_output_dir`. This script enforces that
# `base_output_dir` resolves under `/scratch/$USER/` for SLURM runs.
#
# Environment assumptions
# -----------------------
# - module names match the cluster (Python/CUDA/GCCcore)
# - a virtualenv exists at: /scratch/$USER/venv/budding_detection/
#
# Parallel movies (optional)
# --------------------------
#   MOVIE_PARALLEL_JOBS=3 sbatch scripts/slurm_run_all_per_movie_inference.sh delta_1
# Default: max(1, SLURM_CPUS_PER_TASK / 4). Use 1 if steps are not cached and GPU/CPU
# contention is a concern; raise when eval dirs are warm and mostly Step 6–8 run.
# Outputs
# -------
# - Per-movie pipeline outputs under each YAML's base_output_dir.
# - A combined Step 8 quick-summary table printed to job log.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/delta_infer_<jobid>.log
# ==============================================================================

set -u
exec 2>&1

echo "================================================================================"
echo "YEAST PIPELINE - PER-MOVIE INFERENCE MODE"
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

# One thread per worker process; avoids oversubscription during Stage-1 parallel extraction.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
echo ""

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

# ------------------------------------------------------------------
# Usage
# -----
#   sbatch scripts/slurm_run_all_per_movie_inference.sh delta_1
#   sbatch scripts/slurm_run_all_per_movie_inference.sh delta_4_8 _edges_found
# ------------------------------------------------------------------

DELTA_PATTERN=${1:-delta_1}
MOV_SUFFIX=${2:-""}
TMP_DIR="${WORK_DIR}/.tmp/slurm_inference_${SLURM_JOB_ID:-local_$$}"
SCRATCH_PREFIX="/scratch/$USER/"

mkdir -p "$TMP_DIR"

FAILURES_FILE="$TMP_DIR/failures.txt"
: > "$FAILURES_FILE"

if [[ -z "${MOVIE_PARALLEL_JOBS:-}" ]]; then
    _cpus="${SLURM_CPUS_PER_TASK:-4}"
    MOVIE_PARALLEL_JOBS=$(( _cpus / 4 ))
    (( MOVIE_PARALLEL_JOBS < 1 )) && MOVIE_PARALLEL_JOBS=1
fi
(( MOVIE_PARALLEL_JOBS > 6 )) && MOVIE_PARALLEL_JOBS=6

echo "Using parameters:"
echo "  DELTA_PATTERN       = $DELTA_PATTERN"
echo "  MOV_SUFFIX          = $MOV_SUFFIX"
echo "  TMP_DIR             = $TMP_DIR"
echo "  MOVIE_PARALLEL_JOBS = $MOVIE_PARALLEL_JOBS"
echo "  SLURM_CPUS_PER_TASK = ${SLURM_CPUS_PER_TASK:-unset}"
echo ""

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

CONFIG_FILES=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
ACTIVE_PIPELINE_CONFIG_LIST="$TMP_DIR/active_pipeline_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"

echo "Verifying inputs..."
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    if [ ! -f "$CONFIG_FILE" ]; then
        echo "ERROR: Config file not found: $CONFIG_FILE"
        exit 1
    fi
    echo "  ✓ Config file: $CONFIG_FILE"
done
echo ""

START_TIME=$(date +%s)
TOTAL_STAGE_COUNT=2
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

prepare_inference_config() {
    local CONFIG_FILE="$1"
    local INFER_CONFIG="$2"
    python - <<PY
from pathlib import Path
import os
import re
import yaml

from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CONFIG")
cfg = load_yaml_config(src)
src_input_data = cfg.get("input_data")
src_input_data_seg = cfg.get("input_data_segmentation")
src_lineage = cfg.get("lineage", {}) or {}
src_mother_image_movie = src_lineage.get("mother_image_movie")
expected_movie_match = re.search(r"_mov(\d+)", src.stem)
expected_movie_tag = f"mov{expected_movie_match.group(1)}" if expected_movie_match else None
cfg["mode"] = "inference"
base_output_dir_raw = str(cfg.get("base_output_dir") or "").strip()
base_output_dir = os.path.expanduser(os.path.expandvars(base_output_dir_raw))
if not base_output_dir.startswith(r"$SCRATCH_PREFIX"):
    raise ValueError(
        "base_output_dir must be on scratch for SLURM runs. "
        f"Got: raw={base_output_dir_raw!r}, expanded={base_output_dir!r} in {src}"
    )
with dst.open("w") as f:
    yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

written = yaml.safe_load(dst.read_text()) or {}
written_lineage = written.get("lineage", {}) or {}
if written.get("input_data") != src_input_data:
    raise ValueError(
        f"input_data changed unexpectedly for {src.name}: "
        f"src={src_input_data!r}, dst={written.get('input_data')!r}"
    )
if written.get("input_data_segmentation") != src_input_data_seg:
    raise ValueError(
        f"input_data_segmentation changed unexpectedly for {src.name}: "
        f"src={src_input_data_seg!r}, dst={written.get('input_data_segmentation')!r}"
    )
if written_lineage.get("mother_image_movie") != src_mother_image_movie:
    raise ValueError(
        f"lineage.mother_image_movie changed unexpectedly for {src.name}: "
        f"src={src_mother_image_movie!r}, dst={written_lineage.get('mother_image_movie')!r}"
    )
if expected_movie_tag:
    input_stem = Path(os.path.expanduser(os.path.expandvars(str(src_input_data or "")))).stem
    seg_stem = Path(os.path.expanduser(os.path.expandvars(str(src_input_data_seg or "")))).stem
    mother_stem = Path(os.path.expanduser(os.path.expandvars(str(src_mother_image_movie or "")))).stem
    if expected_movie_tag not in input_stem:
        raise ValueError(
            f"{src.name} expects {expected_movie_tag} but input_data is {src_input_data!r}"
        )
    if expected_movie_tag not in seg_stem:
        raise ValueError(
            f"{src.name} expects {expected_movie_tag} but input_data_segmentation is {src_input_data_seg!r}"
        )
    if src_mother_image_movie is not None and expected_movie_tag not in mother_stem:
        raise ValueError(
            f"{src.name} expects {expected_movie_tag} but lineage.mother_image_movie is "
            f"{src_mother_image_movie!r}"
        )
print(f"Wrote inference config: {dst}")
PY
}

run_one_movie_inference() {
    local CONFIG_FILE="$1"
    local BASENAME INFER_CONFIG EXIT_CODE

    BASENAME=$(basename "$CONFIG_FILE")
    INFER_CONFIG="$TMP_DIR/${BASENAME%.yaml}.inference.yaml"

    echo "--------------------------------------------------------------------------------"
    echo "[$(date +%H:%M:%S)] Preparing inference-only config from: $CONFIG_FILE"
    echo "--------------------------------------------------------------------------------"
    if ! prepare_inference_config "$CONFIG_FILE" "$INFER_CONFIG"; then
        echo "[$(date +%H:%M:%S)] ✗ FAILED while preparing inference config for $CONFIG_FILE"
        echo "$CONFIG_FILE" >> "$FAILURES_FILE"
        return 1
    fi

    echo "[$(date +%H:%M:%S)] Running config: $INFER_CONFIG"
    echo "Command: python -m pipeline.main --config $INFER_CONFIG"
    python -m pipeline.main --config "$INFER_CONFIG"
    EXIT_CODE=$?

    if [ $EXIT_CODE -ne 0 ]; then
        echo "[$(date +%H:%M:%S)] ✗ FAILED: Pipeline exited with error code $EXIT_CODE for $CONFIG_FILE"
        echo "$CONFIG_FILE" >> "$FAILURES_FILE"
        return $EXIT_CODE
    fi

    echo "[$(date +%H:%M:%S)] ✓ Finished inference run for: $CONFIG_FILE"
    echo ""
    return 0
}

if (( MOVIE_PARALLEL_JOBS <= 1 )); then
    stage_start "Inference runs"
    echo "Running movies sequentially (MOVIE_PARALLEL_JOBS=$MOVIE_PARALLEL_JOBS)"
    echo ""
    infer_total=${#CONFIG_FILES[@]}
    infer_idx=0
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
        infer_idx=$((infer_idx + 1))
        infer_remaining=$((infer_total - infer_idx))
        infer_pct=$((infer_idx * 100 / infer_total))
        echo "[Progress][Loop] ${infer_pct}% complete (${infer_idx}/${infer_total} movies, ${infer_remaining} remaining)"
        run_one_movie_inference "$CONFIG_FILE" || exit 1
    done
    stage_finish "Inference runs"
else
    stage_start "Inference runs"
    echo "Running movies in parallel (MOVIE_PARALLEL_JOBS=$MOVIE_PARALLEL_JOBS)"
    echo ""
    _pids=()
    infer_total=${#CONFIG_FILES[@]}
    launched_idx=0
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
        while ((${#_pids[@]} >= MOVIE_PARALLEL_JOBS)); do
            _still=()
            for _pid in "${_pids[@]}"; do
                if kill -0 "$_pid" 2>/dev/null; then
                    _still+=("$_pid")
                fi
            done
            _pids=("${_still[@]}")
            ((${#_pids[@]} >= MOVIE_PARALLEL_JOBS)) && sleep 2
        done
        run_one_movie_inference "$CONFIG_FILE" &
        _pids+=($!)
        launched_idx=$((launched_idx + 1))
        launched_remaining=$((infer_total - launched_idx))
        launched_pct=$((launched_idx * 100 / infer_total))
        echo "[Progress][Loop] ${launched_pct}% launched (${launched_idx}/${infer_total} movies dispatched, ${launched_remaining} not yet dispatched)"
    done
    wait || true

    if [[ -s "$FAILURES_FILE" ]]; then
        echo "✗ FAILED: One or more movies failed:"
        cat "$FAILURES_FILE"
        echo "Log file:"
        echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
        exit 1
    fi
    echo "[Progress][Loop] 100% complete (${infer_total}/${infer_total} movies finished, 0 remaining)"
    stage_finish "Inference runs"
fi

stage_start "Step 8 summary"
python "$WORK_DIR/scripts/print_step8_validation_tables.py" "$ACTIVE_PIPELINE_CONFIG_LIST"
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not build Step 8 quick summary tables"
    exit $EXIT_CODE
fi
stage_finish "Step 8 summary"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo "✓ SUCCESS: All per-movie inference runs completed."
echo "Elapsed time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "Log file:"
echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
echo "================================================================================"

exit 0
