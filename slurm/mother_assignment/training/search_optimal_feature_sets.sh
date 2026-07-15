#!/usr/bin/env bash
#SBATCH --time=08:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=feat_subset_search
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Search for optimal compact feature subsets (beam + greedy + random)
# ==============================================================================
#
# Usage:
#   sbatch scripts/slurm_search_optimal_feature_sets.sh
#   SEARCH_MODE=all sbatch scripts/slurm_search_optimal_feature_sets.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
source "/scratch/${USER}/venv/budding_detection/bin/activate"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

CANDIDATES="${CANDIDATES:-/scratch/${USER}/runtime_data/yeast/experiments/bio_lomo_feature_sets_29345072/interpretable_candidates_anchor_labelled.csv}"
RUN_ROOT="${RUN_ROOT:-/scratch/${USER}/runtime_data/yeast/experiments/bio_robust_comparison_29351771}"
OUT_DIR="${OUT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/feature_subset_search_${SLURM_JOB_ID:-local}}"
SEARCH_MODE="${SEARCH_MODE:-all}"
BIO_CONSTRAINTS="${BIO_CONSTRAINTS:-family_balanced}"
BEAM_WIDTH="${BEAM_WIDTH:-50}"
MAX_SIZE="${MAX_SIZE:-15}"
N_RANDOM="${N_RANDOM:-1500}"

mkdir -p "$OUT_DIR"

python -m mother_assignment.experiments.search_optimal_feature_sets \
  --candidates "$CANDIDATES" \
  --run-root "$RUN_ROOT" \
  --out "$OUT_DIR" \
  --search-mode "$SEARCH_MODE" \
  --candidate-pool-mode stable_pruned_20_plus_bio_core \
  --candidate-pool-size 30 \
  --max-size "$MAX_SIZE" \
  --min-size 5 \
  --beam-width "$BEAM_WIDTH" \
  --n-random "$N_RANDOM" \
  --biological-constraints "$BIO_CONSTRAINTS" \
  --cache-scores

echo "Done: $OUT_DIR/FEATURE_SUBSET_SEARCH.md"
