#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --mem=64gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=delta_4_8
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# SLURM Job Script: Yeast Budding Detection Full Training
# ==============================================================================
#
# What this script does
# ---------------------
# Resolves a single pipeline config from ``SLURM_JOB_NAME`` and runs
# ``python -m pipeline.main --config ...`` for full training/inference flow.
#
# Usage
# -----
#   sbatch --job-name=delta_1 scripts/slurm_full_training_1.sh
#   sbatch --job-name=delta_4_8 scripts/slurm_full_training_1.sh
#
# Execution flow
# --------------
#   1. Load config: configs/pipeline_config_<job_name>.yaml
#   2. Run: python -m pipeline.main --config <config>
#
# Inputs
# ------
# - Config: configs/pipeline_config_${SLURM_JOB_NAME}.yaml
#
# Environment overrides
# ---------------------
#   BUDDING_DETECTION_ROOT=/path/to/repo (if you adapt WORK_DIR manually)
#
# Config file contains all parameters (input_data, model settings, etc.)
# Python code will handle output directory creation automatically
#
# Outputs
# -------
# - Full pipeline outputs at paths defined in resolved YAML.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log
#
# Expected runtime: ~12 hours on A100 GPU for 200 epochs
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

# Load required modules
echo "Loading modules..."
module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source /scratch/$USER/venv/budding_detection/bin/activate
which python
python --version
echo ""

# Set working directory
WORK_DIR=$HOME/budding_detection
cd $WORK_DIR
echo "Working directory: $(pwd)"
echo ""

# Configuration - dynamically select based on job name
CONFIG_FILE="$WORK_DIR/configs/pipeline_config_${SLURM_JOB_NAME}.yaml"

# Verify config file exists
echo "Verifying inputs..."
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi
echo "  ✓ Config file: $CONFIG_FILE"
echo ""

# Display configuration summary
echo "================================================================================"
echo "CONFIGURATION"
echo "================================================================================"
echo "Config file: $CONFIG_FILE"
echo ""
echo "SLURM Resources:"
echo "  - Time limit: $SLURM_JOB_TIME_LIMIT (requested: ${SBATCH_TIMELIMIT:-12:00:00})"
echo "  - Memory: $SLURM_MEM_PER_NODE MB"
echo "  - GPUs: $SLURM_JOB_GPUS"
echo "  - CPUs: $SLURM_CPUS_PER_TASK"
echo "================================================================================"
echo ""

# Run the pipeline
echo "Starting pipeline execution..."
echo "Command: python -m pipeline.main --config $CONFIG_FILE"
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

stage_start "Pipeline run"
python -m pipeline.main --config "$CONFIG_FILE"
stage_finish "Pipeline run"

EXIT_CODE=$?
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ SUCCESS: Pipeline completed successfully!"
    echo ""
    echo "Check the log file for output directory location:"
    echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
else
    echo "✗ FAILED: Pipeline exited with error code $EXIT_CODE"
    echo ""
    echo "Check the log file for details:"
    echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
fi

echo "================================================================================"
stage_start "Finalization"
stage_finish "Finalization"

exit $EXIT_CODE
