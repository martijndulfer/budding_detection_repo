#!/usr/bin/env bash
#SBATCH --time=12:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=crop_feat13
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Targeted feature-subset search per crop-detail approach (new candidates)
# ==============================================================================
#
# Beam + exhaustive compact audit (thesis_final_13 optimality, n<=13 fast LOMO).
# Approaches: baseline + crop_percentile crop_otsu sauvola local_mean
#
# Uses labelled candidates from prior LOMO run by default:
#   CANDIDATES_ROOT=.../lomo_thesis13_29511456
#
#   sbatch scripts/slurm_crop_detail_feature_subset_search.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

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
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/feature_subset_search_${SLURM_JOB_ID:-local}}"
CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_29497240}"
CANDIDATES_ROOT="${CANDIDATES_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
RUN_ROOT="${RUN_ROOT:-${SCRATCH_ROOT}/experiments/bio_robust_comparison_29351771}"

SEARCH_MODE="${SEARCH_MODE:-beam,exhaustive_compact,thesis_neighbor}"
MAX_SIZE="${MAX_SIZE:-13}"
MIN_SIZE="${MIN_SIZE:-5}"
BEAM_WIDTH="${BEAM_WIDTH:-50}"
COMPARABLE_TOLERANCE="${COMPARABLE_TOLERANCE:-0.005}"

echo "================================================================================"
echo "CROP DETAIL FEATURE SUBSET SEARCH"
echo "================================================================================"
echo "Job ID:           ${SLURM_JOB_ID:-local}"
echo "OUT_ROOT:         $OUT_ROOT"
echo "CANDIDATES_ROOT:  $CANDIDATES_ROOT"
echo "CROP_RUN_ROOT:    $CROP_RUN_ROOT"
echo "SEARCH_MODE:      $SEARCH_MODE (max_size=$MAX_SIZE)"
echo ""

python -m experiments.run_crop_detail_feature_subset_search \
  --out "$OUT_ROOT" \
  --candidates-root "$CANDIDATES_ROOT" \
  --crop-run-root "$CROP_RUN_ROOT" \
  --production-experiment-dir "$PRODUCTION_EXPERIMENT_DIR" \
  --run-root "$RUN_ROOT" \
  --delta-pattern delta_1 \
  --search-mode "$SEARCH_MODE" \
  --reference-feature-set thesis_final_13 \
  --baseline-feature-set bio_core_8 \
  --max-size "$MAX_SIZE" \
  --min-size "$MIN_SIZE" \
  --beam-width "$BEAM_WIDTH" \
  --biological-constraints family_balanced \
  --comparable-tolerance "$COMPARABLE_TOLERANCE"

echo ""
echo "================================================================================"
echo "CROP DETAIL FEATURE SEARCH COMPARISON"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/crop_detail_feature_search_comparison.csv" ]]; then
  column -t -s, "${OUT_ROOT}/crop_detail_feature_search_comparison.csv" 2>/dev/null \
    || cat "${OUT_ROOT}/crop_detail_feature_search_comparison.csv"
fi
echo ""
echo "Per-approach reports:"
for approach in baseline crop_percentile crop_otsu sauvola local_mean; do
  report="${OUT_ROOT}/${approach}/FEATURE_SUBSET_SEARCH.md"
  if [[ -f "$report" ]]; then
    echo "  $report"
  fi
done
echo ""
echo "Finished: $(date)"
echo "================================================================================"
