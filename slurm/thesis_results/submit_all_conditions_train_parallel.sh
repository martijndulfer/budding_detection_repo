#!/usr/bin/env bash
# Re-run thesis_results training for all crop_detail x track_version conditions in parallel.
# Uses existing inputs/built_features/candidates_labelled.csv (no upstream / shortlist rebuild).
#
#   bash slurm/thesis_results/submit_all_conditions_train_parallel.sh
#
# Optional env:
#   OUT_ROOT=/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765
#   OVERWRITE=1   # retrain all model families (default)
#   REUSE=1       # skip already-complete families

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/run_thesis_results_condition_train.sh"

export OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/thesis_results/experiment_30039765}"
export OVERWRITE="${OVERWRITE:-1}"
export REUSE="${REUSE:-0}"

CROP_DETAILS=(baseline crop_otsu crop_percentile)
TRACK_VERSIONS=(unmerged merged)

echo "Submitting thesis_results condition training (daughter-filter fix rerun)"
echo "  OUT_ROOT=${OUT_ROOT}"
echo "  OVERWRITE=${OVERWRITE}  REUSE=${REUSE}"
echo "  REBUILD_UPSTREAM=0  VERIFY_ONLY=1  (candidates_labelled.csv preserved)"
echo ""

for crop in "${CROP_DETAILS[@]}"; do
  for track in "${TRACK_VERSIONS[@]}"; do
  job=$(sbatch --parsable \
    --export=ALL,ONLY_CROP_DETAIL="${crop}",ONLY_TRACK_VERSION="${track}",OUT_ROOT="${OUT_ROOT}",OVERWRITE="${OVERWRITE}",REUSE="${REUSE}",REBUILD_UPSTREAM=0,VERIFY_ONLY=1 \
    "$TRAIN_SCRIPT")
  echo "  ${crop} / ${track}: job ${job}"
  done
done

echo ""
echo "Logs: /scratch/${USER}/runtime_data/yeast/slurm_logs/thesis_cond_<jobid>.log"
