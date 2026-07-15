#!/usr/bin/env bash
#SBATCH --job-name=crop_research_bundles
#SBATCH --partition=regularshort
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

LABELLED_CSV="${LABELLED_CSV:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456/crop_otsu/features/candidates_labelled.csv}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/research_model_bundles}"
EXPORT="${EXPORT:-both}"

python "$WORK_DIR/experiments/export_crop_detail_research_bundles.py" \
  --labelled-csv "$LABELLED_CSV" \
  --out-root "$OUT_ROOT" \
  --export "$EXPORT"

echo "Bundles written under $OUT_ROOT/_canonical/"
