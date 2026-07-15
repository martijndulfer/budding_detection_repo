#!/usr/bin/env bash
#SBATCH --job-name=crop_pseudo_lomo
#SBATCH --partition=regularshort
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
mkdir -p "${SCRATCH_ROOT}/slurm_logs"

source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

LOMO_SOURCE_DIR="${LOMO_SOURCE_DIR:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/pseudo_label_lomo_${SLURM_JOB_ID:-local}}"
APPROACH="${APPROACH:-crop_otsu}"

python "$WORK_DIR/experiments/run_crop_detail_pseudo_label_lomo.py" \
  --lomo-source-dir "$LOMO_SOURCE_DIR" \
  --approach "$APPROACH" \
  --out "$OUT_ROOT"

echo ""
echo "Output: $OUT_ROOT/comparison.csv"
echo "Report: $OUT_ROOT/REPORT.md"
