#!/usr/bin/env bash
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=label_free_rank
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Isolated label-free mother ranking experiment suite
# ==============================================================================
#
# Compares on thesis_final_13 (and family ablations):
#   - pairwise_logreg_13              (supervised upper bound)
#   - untrained_equal_13              (equal-weight biological energy)
#   - untrained_bio_13                (hand-tuned biological weights)
#   - self_supervised_consistency_13  (consistency-trained, no manual labels)
#   - family ablation variants
#
# Requires an existing labelled interpretable candidate table (no feature rebuild).
#
# Usage:
#   sbatch scripts/slurm_label_free_ranking_experiments.sh
#   RUN_NAME=my_label_free sbatch scripts/slurm_label_free_ranking_experiments.sh
#
# Environment overrides:
#   CANDIDATES=...     labelled interpretable_candidates CSV
#   RUN_NAME=...       output subdirectory under experiments/
#   CONFIG=...         YAML config (default: label_free_ranking/config.yaml)
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "LABEL-FREE MOTHER RANKING EXPERIMENTS"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
RUN_NAME="${RUN_NAME:-label_free_ranking_${SLURM_JOB_ID:-local}}"
OUTPUT_ROOT="$SCRATCH_ROOT/experiments/$RUN_NAME"

DEFAULT_CANDIDATES="$SCRATCH_ROOT/experiments/bio_lomo_feature_sets_29345072/interpretable_candidates_anchor_labelled.csv"
CANDIDATES="${CANDIDATES:-$DEFAULT_CANDIDATES}"

CONFIG="${CONFIG:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments/label_free_ranking/config.yaml}"

mkdir -p "$OUTPUT_ROOT" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

echo "Using:"
echo "  WORK_DIR     = $WORK_DIR"
echo "  CANDIDATES   = $CANDIDATES"
echo "  CONFIG       = $CONFIG"
echo "  OUTPUT_ROOT  = $OUTPUT_ROOT"
echo ""

if [[ ! -f "$CANDIDATES" ]]; then
  echo "ERROR: Candidate table not found: $CANDIDATES"
  echo "Set CANDIDATES=... to an existing interpretable_candidates_anchor_labelled.csv"
  exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: Config not found: $CONFIG"
  exit 1
fi

python -m mother_assignment.experiments.label_free_ranking \
  --candidates "$CANDIDATES" \
  --out "$OUTPUT_ROOT" \
  --config "$CONFIG" \
  --candidate-filter none

echo ""
echo "================================================================================"
echo "DONE"
echo "Output root:"
echo "  $OUTPUT_ROOT"
echo ""
echo "Key reports:"
echo "  $OUTPUT_ROOT/LABEL_FREE_RANKING_MATRIX.md"
echo "  $OUTPUT_ROOT/combined_summary.csv"
echo "  $OUTPUT_ROOT/experiment_index.json"
echo ""
echo "Per-experiment summaries:"
for exp_dir in "$OUTPUT_ROOT"/*/; do
  if [[ -f "${exp_dir}lomo_summary.csv" ]]; then
    echo "  ${exp_dir}lomo_summary.csv"
  fi
done
echo "Finished: $(date)"
echo "================================================================================"
