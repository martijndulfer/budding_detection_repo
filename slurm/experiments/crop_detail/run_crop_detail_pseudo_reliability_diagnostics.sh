#!/usr/bin/env bash
#SBATCH --job-name=crop_pseudo_rel
#SBATCH --partition=regularshort
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

LABELLED_CSV="${LABELLED_CSV:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456/crop_otsu/features/candidates_labelled.csv}"
PSEUDO_PRED="${PSEUDO_PRED:-${SCRATCH_ROOT}/crop_detail_threshold/pseudo_label_lomo_local/lomo_predictions.csv}"
HYBRID_PRED="${HYBRID_PRED:-${SCRATCH_ROOT}/crop_detail_threshold/hybrid_pseudo_lomo_local/lomo_predictions.csv}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/pseudo_reliability_diagnostics_${SLURM_JOB_ID:-local}}"

python "$WORK_DIR/experiments/run_crop_detail_pseudo_reliability_diagnostics.py" \
  --labelled-csv "$LABELLED_CSV" \
  --pseudo-predictions "$PSEUDO_PRED" \
  --hybrid-predictions "$HYBRID_PRED" \
  --out "$OUT_ROOT"

echo "Report: $OUT_ROOT/PSEUDO_RELIABILITY_REPORT.md"
