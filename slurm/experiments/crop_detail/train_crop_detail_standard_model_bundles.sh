#!/usr/bin/env bash
#SBATCH --job-name=crop_std_bundle
#SBATCH --partition=regularshort
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=/scratch/p324228/runtime_data/yeast/slurm_logs/crop_std_bundle_%j.log
#SBATCH --error=/scratch/p324228/runtime_data/yeast/slurm_logs/crop_std_bundle_%j.err

set -euo pipefail

REPO_ROOT="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "$REPO_ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/pipeline/lineages:${PYTHONPATH:-}"

# shellcheck source=/dev/null
if [[ -f /scratch/p324228/venv/budding_detection/bin/activate ]]; then
  source /scratch/p324228/venv/budding_detection/bin/activate
fi

LABELLED_CSV="${LABELLED_CSV:-/scratch/p324228/runtime_data/yeast/crop_detail_threshold/lomo_thesis13_29511456/crop_otsu/features/candidates_labelled.csv}"
OUT_ROOT="${OUT_ROOT:-/scratch/p324228/runtime_data/yeast/crop_detail_threshold/standard_model_bundles_${SLURM_JOB_ID}}"
MODELS=${MODELS:-"pairwise_logreg extra_trees"}
TRAINING_SCHEME="${TRAINING_SCHEME:-all}"
PAIRWISE_FEATURE_SET="${PAIRWISE_FEATURE_SET:-thesis_final_13}"
EXTRA_TREES_FEATURE_SET="${EXTRA_TREES_FEATURE_SET:-thesis_final_13_normalized}"
SEED="${SEED:-7}"

EXTRA_ARGS=()
if [[ "${SEQUENTIAL_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--sequential-only)
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi
if [[ -n "${MAX_TRAIN_MOVIES:-}" ]]; then
  EXTRA_ARGS+=(--max-train-movies "$MAX_TRAIN_MOVIES")
fi

python "$REPO_ROOT/experiments/train_crop_detail_standard_model_bundles.py" \
  --labelled-csv "$LABELLED_CSV" \
  --out-root "$OUT_ROOT" \
  --approach crop_otsu \
  --models $MODELS \
  --training-scheme "$TRAINING_SCHEME" \
  --pairwise-feature-set "$PAIRWISE_FEATURE_SET" \
  --extra-trees-feature-set "$EXTRA_TREES_FEATURE_SET" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "Standard model bundles written to: $OUT_ROOT"
echo "Report: $OUT_ROOT/SLURM_REPORT.md"
