#!/usr/bin/env bash
# Submit parallel thesis_results training for one crop_detail (unmerged + merged).
#
#   bash slurm/thesis_results/submit_condition_train_parallel.sh crop_otsu
#   bash slurm/thesis_results/submit_condition_train_parallel.sh baseline
#
# Optional env (forwarded to both jobs):
#   OUT_ROOT=...  OVERWRITE=1  REUSE=0

set -euo pipefail

CROP_DETAIL="${1:?Usage: $0 <crop_detail>  e.g. baseline, crop_otsu, crop_percentile}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/run_thesis_results_condition_train.sh"

export OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/thesis_results/experiment_30039765}"
export OVERWRITE="${OVERWRITE:-1}"

job_um=$(sbatch --parsable --export=ALL,ONLY_CROP_DETAIL="${CROP_DETAIL}",ONLY_TRACK_VERSION=unmerged,OUT_ROOT="${OUT_ROOT}",OVERWRITE="${OVERWRITE}",REBUILD_UPSTREAM=0,VERIFY_ONLY=1 "$TRAIN_SCRIPT")
job_m=$(sbatch --parsable --export=ALL,ONLY_CROP_DETAIL="${CROP_DETAIL}",ONLY_TRACK_VERSION=merged,OUT_ROOT="${OUT_ROOT}",OVERWRITE="${OVERWRITE}",REBUILD_UPSTREAM=0,VERIFY_ONLY=1 "$TRAIN_SCRIPT")

echo "Submitted ${CROP_DETAIL} training (parallel):"
echo "  unmerged: ${job_um}"
echo "  merged:   ${job_m}"
echo "  OUT_ROOT: ${OUT_ROOT}"
echo "Logs:"
echo "  /scratch/${USER}/runtime_data/yeast/slurm_logs/thesis_cond_${job_um}.log"
echo "  /scratch/${USER}/runtime_data/yeast/slurm_logs/thesis_cond_${job_m}.log"
