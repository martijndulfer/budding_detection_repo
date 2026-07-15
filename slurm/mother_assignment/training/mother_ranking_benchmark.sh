#!/usr/bin/env bash
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=rank_bench
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Mother-ranking benchmark (thesis comparison table)
#   random, nearest centroid, max overlap, untrained bio/equal, self-supervised,
#   pairwise logreg, logreg classifier, linear SVM (all thesis_final_13).
#
#   sbatch scripts/slurm_mother_ranking_benchmark.sh
#   CANDIDATES=/path/to/candidates_labelled.csv sbatch scripts/slurm_mother_ranking_benchmark.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "MOTHER-RANKING BENCHMARK"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
RUN_NAME="${RUN_NAME:-mother_ranking_benchmark_${SLURM_JOB_ID:-local}}"
OUTPUT_ROOT="$SCRATCH_ROOT/experiments/$RUN_NAME"
CROP_RUN_ROOT="${CROP_RUN_ROOT:-$SCRATCH_ROOT/crop_detail_threshold/run_29497240}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-$SCRATCH_ROOT/experiments/delta_1_27206857}"
CONFIG="${CONFIG:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments/mother_ranking_benchmark/config.yaml}"
CANDIDATES="${CANDIDATES:-}"

mkdir -p "$OUTPUT_ROOT" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

echo "WORK_DIR:                  $WORK_DIR"
echo "OUTPUT_ROOT:               $OUTPUT_ROOT"
echo "CROP_RUN_ROOT:             $CROP_RUN_ROOT"
echo "PRODUCTION_EXPERIMENT_DIR: $PRODUCTION_EXPERIMENT_DIR"
echo "CONFIG:                    $CONFIG"
echo "CANDIDATES:                ${CANDIDATES:-<rebuild from crop-run-root>}"
echo ""

CMD=(
  python -m mother_assignment.experiments.mother_ranking_benchmark
  --out "$OUTPUT_ROOT"
  --config "$CONFIG"
  --delta-pattern delta_1
  --candidate-filter none
)
if [[ -n "$CANDIDATES" ]]; then
  CMD+=(--candidates "$CANDIDATES")
else
  CMD+=(
    --crop-run-root "$CROP_RUN_ROOT"
    --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR"
  )
fi

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "BENCHMARK COMPARISON"
echo "================================================================================"
if [[ -f "$OUTPUT_ROOT/benchmark_comparison.csv" ]]; then
  column -t -s, "$OUTPUT_ROOT/benchmark_comparison.csv" 2>/dev/null || cat "$OUTPUT_ROOT/benchmark_comparison.csv"
fi
echo ""
echo "Report: $OUTPUT_ROOT/MOTHER_RANKING_BENCHMARK.md"
echo "Finished: $(date)"
echo "================================================================================"
