#!/usr/bin/env bash
#SBATCH --job-name=bud_extract_ov
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --partition=regularshort
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --export=ALL

# ==============================================================================
# Bud extraction + overlay experiment (steps 3 and 5 only)
# ==============================================================================
#
# Runs TAP bud_extraction on cached TArrow features, then budding TrackPy +
# overlays. No Cellpose segmentation, no lineage assignment.
#
# Outputs per movie under OUT/eval_movN/:
#   budding_regions/budding_regions.npy
#   budding_regions/budding_regions.tif
#   budding_regions/budding_regions_overlay.tif
#   budding_regions/budding_regions_detection_masks.npz
#   annotations/regions.csv
#   annotations/budding_annotations.csv
#   annotations/budding_visualization.tif
#
# Usage:
#   sbatch scripts/slurm_bud_extraction_overlay.sh
#   MOVIES="mov1 mov2" sbatch scripts/slurm_bud_extraction_overlay.sh
#   IN_PLACE=1 sbatch scripts/slurm_bud_extraction_overlay.sh
#
# Environment:
#   EXPERIMENT_DIR  — source of cached features (default: delta_1 production)
#   OUT             — write root (default: isolated under bud_extraction_overlay/)
#   IN_PLACE=1      — write into EXPERIMENT_DIR eval_mov* (same as full pipeline layout)
#   DELTA_PATTERN   — config name prefix (default: delta_1)
#   MOV_SUFFIX      — optional config suffix (default: empty)
#   MOVIES          — space-separated movie list (default: mov1..mov6)
#   MOVIE_PARALLEL_WORKERS — default: min(2, cpus/4)
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "BUD EXTRACTION + OVERLAY EXPERIMENT (steps 3 + 5)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
source "/scratch/${USER}/venv/budding_detection/bin/activate"
which python
python --version
echo ""

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"
MOV_SUFFIX="${MOV_SUFFIX:-}"
MOVIES_STR="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
read -r -a MOVIE_ARR <<< "$MOVIES_STR"

if [[ "${IN_PLACE:-0}" == "1" ]]; then
  OUT="${EXPERIMENT_DIR}"
else
  OUT="${OUT:-/scratch/${USER}/runtime_data/yeast/bud_extraction_overlay/run_${SLURM_JOB_ID:-local}}"
fi

_cpus="${SLURM_CPUS_PER_TASK:-8}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-$(( _cpus / 4 ))}"
(( MOVIE_PARALLEL_WORKERS < 1 )) && MOVIE_PARALLEL_WORKERS=1
(( MOVIE_PARALLEL_WORKERS > 6 )) && MOVIE_PARALLEL_WORKERS=6

echo "EXPERIMENT_DIR=$EXPERIMENT_DIR"
echo "OUT=$OUT"
echo "IN_PLACE=${IN_PLACE:-0}"
echo "DELTA_PATTERN=$DELTA_PATTERN"
echo "MOV_SUFFIX=$MOV_SUFFIX"
echo "MOVIES=${MOVIE_ARR[*]}"
echo "MOVIE_PARALLEL_WORKERS=$MOVIE_PARALLEL_WORKERS"
echo ""

python -u -m pipeline.experiments.bud_extraction_overlay.run \
  --experiment-dir "$EXPERIMENT_DIR" \
  --out "$OUT" \
  --delta-pattern "$DELTA_PATTERN" \
  --mov-suffix "$MOV_SUFFIX" \
  --movies "${MOVIE_ARR[@]}" \
  --movie-parallel-workers "$MOVIE_PARALLEL_WORKERS"

echo ""
echo "================================================================================"
echo "Finished: $(date)"
echo "Manifest: ${OUT}/bud_extraction_overlay_manifest.json"
echo "Log:      /scratch/${USER}/runtime_data/yeast/slurm_logs/bud_extract_ov_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
