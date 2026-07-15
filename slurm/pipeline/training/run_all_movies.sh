#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --mem=64gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=delta_batch
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# cpus-per-task should be >= feature_preprocess.stage1_parallel_workers in mov YAML (4).

# ==============================================================================
# SLURM job: run full pipeline for mov1..mov6
# ==============================================================================
#
# What this script does
# ---------------------
# Runs `python -m pipeline.main --config ...` for movie-specific pipeline
# configs (mov1..mov6) in sequence.
#
# Usage
# -----
#   sbatch scripts/slurm_run_all.sh <DELTA_PATTERN> [MOV_SUFFIX]
#
# Examples
# --------
#   sbatch scripts/slurm_run_all.sh delta_1
#   sbatch scripts/slurm_run_all.sh delta_4_8 _edges_found
#
# Inputs
# ------
# - configs/pipeline_config_<DELTA_PATTERN>_mov{1,2,3,4,5,6}<MOV_SUFFIX>.yaml
#
# Environment overrides
# ---------------------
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
# Outputs
# -------
# - Full pipeline outputs per movie under each YAML's base_output_dir.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/delta_batch_<jobid>.log
# ==============================================================================

exec 2>&1

echo "================================================================================"
echo "YEAST BUDDING DETECTION PIPELINE"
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

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
echo ""

WORK_DIR=$HOME/budding_detection
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

echo "Source file checks:"
grep -n "def assign_daughters" "$WORK_DIR/pipeline/lineages/pipeline.py" || true
grep -n "assign_mothers_after_daughters" "$WORK_DIR/pipeline/step6_track_lineages.py" || true
grep -n "mov{i}" "$WORK_DIR/pipeline/step6_track_lineages.py" || true
echo ""

echo "Python import check:"
python - <<'PY'
import sys, inspect
import pipeline
import pipeline.lineages
import pipeline.step6_track_lineages

print("sys.executable:", sys.executable)
print("pipeline.__file__:", inspect.getfile(pipeline))
print("pipeline.lineages.__file__:", inspect.getfile(pipeline.lineages))
print("pipeline.step6_track_lineages.__file__:", inspect.getfile(pipeline.step6_track_lineages))
print("sys.path[0:5]:", sys.path[:5])
print("has assign_daughters:", hasattr(pipeline.lineages, "assign_daughters"))
PY
echo ""

# ------------------------------------------------------------------
# Read arguments from sbatch.
# Usage
# -----
#   sbatch script.sh delta_1
#   sbatch script.sh delta_4_8 _edges_found
# ------------------------------------------------------------------

DELTA_PATTERN=${1:-delta_1}
MOV_SUFFIX=${2:-""}
SCRATCH_PREFIX="/scratch/$USER/"

echo "Using parameters:"
echo "  DELTA_PATTERN = $DELTA_PATTERN"
echo "  MOV_SUFFIX    = $MOV_SUFFIX"
echo ""


CONFIG_FILES=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)

echo "Verifying inputs..."
echo "  DELTA_PATTERN = $DELTA_PATTERN"
echo "  MOV_SUFFIX    = $MOV_SUFFIX"
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    if [ ! -f "$CONFIG_FILE" ]; then
        echo "ERROR: Config file not found: $CONFIG_FILE"
        exit 1
    fi
    BASE_OUTPUT_DIR=$(python - <<PY
import os
from pathlib import Path
from pipeline.config import load_yaml_config
cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
raw = str(cfg.get("base_output_dir") or "").strip()
print(os.path.expanduser(os.path.expandvars(raw)))
PY
)
    if [[ "$BASE_OUTPUT_DIR" != "$SCRATCH_PREFIX"* ]]; then
        echo "ERROR: base_output_dir must be on scratch for SLURM runs."
        echo "  Config: $CONFIG_FILE"
        echo "  base_output_dir: $BASE_OUTPUT_DIR"
        exit 1
    fi
    echo "  ✓ Config file: $CONFIG_FILE"
done
echo ""

echo "================================================================================"
echo "CONFIGURATION"
echo "================================================================================"
echo "SLURM Resources:"
echo "  - Time limit: $SLURM_JOB_TIME_LIMIT (requested: ${SBATCH_TIMELIMIT:-12:00:00})"
echo "  - Memory: $SLURM_MEM_PER_NODE MB"
echo "  - GPUs: $SLURM_JOB_GPUS"
echo "  - CPUs: $SLURM_CPUS_PER_TASK"
echo "================================================================================"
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

stage_start "Pipeline runs"
run_total=${#CONFIG_FILES[@]}
run_idx=0
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    run_idx=$((run_idx + 1))
    run_remaining=$((run_total - run_idx))
    run_pct=$((run_idx * 100 / run_total))
    echo "[Progress][Loop] ${run_pct}% complete (${run_idx}/${run_total} configs, ${run_remaining} remaining)"
    echo "--------------------------------------------------------------------------------"
    echo "Running config: $CONFIG_FILE"
    echo "Command: python -m pipeline.main --config $CONFIG_FILE"
    echo "--------------------------------------------------------------------------------"

    python -m pipeline.main --config "$CONFIG_FILE"
    EXIT_CODE=$?

    if [ $EXIT_CODE -ne 0 ]; then
        echo "✗ FAILED: Pipeline exited with error code $EXIT_CODE for $CONFIG_FILE"
        echo "Log file:"
        echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
        exit $EXIT_CODE
    fi

    echo "✓ Finished: $CONFIG_FILE"
    echo ""
done
stage_finish "Pipeline runs"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo "✓ SUCCESS: All pipeline runs completed successfully!"
echo "Elapsed time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "Log file:"
echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
echo "================================================================================"
stage_start "Finalization"
stage_finish "Finalization"

exit 0