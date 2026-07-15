#!/usr/bin/env bash
#SBATCH --job-name=crop_nl_diag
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

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

EXPERIMENT_DIR="${EXPERIMENT_DIR:-${SCRATCH_ROOT}/crop_detail_threshold/nonlinear_lomo_thesis13_29730969}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/nonlinear_lomo_thesis13_diagnostics_${SLURM_JOB_ID:-local}}"

python -m experiments.run_crop_detail_nonlinear_diagnostics \
  --experiment-dir "$EXPERIMENT_DIR" \
  --out "$OUT_ROOT"

echo ""
echo "Diagnostics: ${OUT_ROOT}/DIAGNOSIS.md"
if [[ -f "${OUT_ROOT}/per_movie_comparison.csv" ]]; then
  column -t -s, "${OUT_ROOT}/per_movie_comparison.csv"
fi
