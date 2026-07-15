#!/usr/bin/env bash
#SBATCH --job-name=crop_ensemble
#SBATCH --partition=regularshort
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/p324228/runtime_data/yeast/slurm_logs/crop_ensemble_%j.log
#SBATCH --error=/scratch/p324228/runtime_data/yeast/slurm_logs/crop_ensemble_%j.err

set -euo pipefail

REPO_ROOT="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/pipeline/lineages:${PYTHONPATH:-}"

if [[ -f /scratch/p324228/venv/budding_detection/bin/activate ]]; then
  source /scratch/p324228/venv/budding_detection/bin/activate
fi

BUNDLE_ROOT="${BUNDLE_ROOT:-/scratch/p324228/runtime_data/yeast/crop_detail_threshold/standard_model_bundles_29736448}"
OUT_DIR="${OUT_DIR:-/scratch/p324228/runtime_data/yeast/crop_detail_threshold/ensemble_agreement_${SLURM_JOB_ID:-local}}"

PAIRWISE_PRED="${PAIRWISE_PRED:-}"
ET_PRED="${ET_PRED:-}"

ARGS=(--out "$OUT_DIR")
if [[ -n "$BUNDLE_ROOT" && -d "$BUNDLE_ROOT" ]]; then
  ARGS+=(--bundle-root "$BUNDLE_ROOT")
fi
if [[ -n "$PAIRWISE_PRED" ]]; then
  ARGS+=(--pairwise-predictions "$PAIRWISE_PRED")
fi
if [[ -n "$ET_PRED" ]]; then
  ARGS+=(--extra-trees-predictions "$ET_PRED")
fi

python "$REPO_ROOT/experiments/run_crop_detail_ensemble_agreement.py" "${ARGS[@]}"

echo ""
echo "Ensemble diagnostics: $OUT_DIR/ENSEMBLE_REPORT.md"
