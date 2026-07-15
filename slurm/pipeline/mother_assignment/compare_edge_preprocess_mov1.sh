#!/usr/bin/env bash
#SBATCH --job-name=edge_ab_mov1
#SBATCH --partition=gpumedium
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/edge_ab_mov1_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/edge_ab_mov1_%j.log
#SBATCH --export=ALL

# ==============================================================================
# A/B: ImageJ edge_2 vs Python Phase-0 edge_2 on mov1 (steps 1–8 + comparison)
# ==============================================================================
#
#   sbatch slurm/pipeline/mother_assignment/compare_edge_preprocess_mov1.sh
#
# Optional:
#   SKIP_IMAGEJ_RUN=1
#   IMAGEJ_EXPERIMENT=/scratch/$USER/.../delta_1_27206857   # reuse production eval
#   RUN_BUDSEG=0   # skip steps 1–5 (both arms must already exist)
#   RUN_LINEAGE=0  # skip steps 6–8
#   RUN_COMPARE=1  # default; set 0 to only run pipeline arms
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/pipeline/mother_assignment/_common.sh"

module load CUDA/12.6.0 2>/dev/null || true

JOB_ID="${SLURM_JOB_ID:-local}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
TARROW_MODEL_EXPERIMENT_DIR="${TARROW_MODEL_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
REPORT_ROOT="${REPORT_ROOT:-${SCRATCH_ROOT}/edge_preprocess_ab_mov1_${JOB_ID}}"

IMAGEJ_CFG="${WORK_DIR}/configs/edge_preprocess_ab/mov1_imagej.yaml"
PYTHON_CFG="${WORK_DIR}/configs/edge_preprocess_ab/mov1_python.yaml"

SKIP_IMAGEJ_RUN="${SKIP_IMAGEJ_RUN:-0}"
RUN_BUDSEG="${RUN_BUDSEG:-1}"
RUN_LINEAGE="${RUN_LINEAGE:-1}"
RUN_COMPARE="${RUN_COMPARE:-1}"

IMAGEJ_EXPERIMENT="${IMAGEJ_EXPERIMENT:-${SCRATCH_ROOT}/experiments/edge_preprocess_ab_imagej_mov1}"
PYTHON_EXPERIMENT="${PYTHON_EXPERIMENT:-${SCRATCH_ROOT}/experiments/edge_preprocess_ab_python_mov1}"

mkdir -p "$REPORT_ROOT" "${SCRATCH_ROOT}/slurm_logs"

echo "Edge preprocess A/B (mov1)"
echo "  ImageJ experiment:  $IMAGEJ_EXPERIMENT"
echo "  Python experiment:  $PYTHON_EXPERIMENT"
echo "  Report:             $REPORT_ROOT"
echo ""

run_budseg() {
  local cfg="$1"
  local label="$2"
  echo "--------------------------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] Steps 1–5 ($label): $cfg"
  echo "--------------------------------------------------------------------------------"
  python - <<PY
from pathlib import Path

from pipeline.config import load_pipeline_config
from pipeline.main_budding_segmentation import run_budding_segmentation_pipeline
from pipeline.paths import expand_path

src = Path(r"${cfg}")
tarrow_src = Path(r"${TARROW_MODEL_EXPERIMENT_DIR}")
config = load_pipeline_config(src)
experiment_dir = Path(expand_path(config.tarrow.experiment_dir))
print(f"Output experiment: {experiment_dir}")
print(f"TArrow model source: {tarrow_src}")
run_budding_segmentation_pipeline(
    input_data=config.input_data,
    experiment_dir=experiment_dir,
    config=config,
    tarrow_experiment_dir=tarrow_src,
    cellpose_model_path=config.cellpose.model_path,
    input_data_segmentation=config.input_data_segmentation,
    train_tarrow=config.tarrow.train,
    source_config_path=src,
)
PY
}

run_lineage() {
  local cfg="$1"
  local exp="$2"
  local label="$3"
  echo "--------------------------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] Steps 6–8 ($label): $cfg"
  echo "--------------------------------------------------------------------------------"
  python -m pipeline.main_lineage_assignment \
    --config "$cfg" \
    --experiment-dir "$exp"
}

imagej_eval="${IMAGEJ_EXPERIMENT}/eval_mov1"
python_eval="${PYTHON_EXPERIMENT}/eval_mov1"

if [[ "$RUN_BUDSEG" == "1" ]]; then
  if [[ "$SKIP_IMAGEJ_RUN" == "1" ]]; then
    echo "SKIP_IMAGEJ_RUN=1 — using existing ImageJ arm at $imagej_eval"
    if [[ ! -d "$imagej_eval/segmentation" ]]; then
      echo "ERROR: expected segmentation outputs under $imagej_eval"
      exit 1
    fi
  else
    run_budseg "$IMAGEJ_CFG" "imagej"
  fi
  run_budseg "$PYTHON_CFG" "python"
else
  echo "RUN_BUDSEG=0 — expecting existing eval dirs"
fi

if [[ "$RUN_LINEAGE" == "1" ]]; then
  run_lineage "$IMAGEJ_CFG" "$IMAGEJ_EXPERIMENT" "imagej"
  run_lineage "$PYTHON_CFG" "$PYTHON_EXPERIMENT" "python"
fi

if [[ "$RUN_COMPARE" == "1" ]]; then
  echo "--------------------------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] Comparing outcomes"
  echo "--------------------------------------------------------------------------------"
  python "${WORK_DIR}/scripts/compare_edge_preprocess_outcomes.py" \
    --imagej-eval "$imagej_eval" \
    --python-eval "$python_eval" \
    --output-dir "$REPORT_ROOT"
fi

echo ""
echo "Done."
echo "  ImageJ eval:  $imagej_eval"
echo "  Python eval:  $python_eval"
echo "  Report:       $REPORT_ROOT/edge_preprocess_comparison_summary.json"
echo ""
