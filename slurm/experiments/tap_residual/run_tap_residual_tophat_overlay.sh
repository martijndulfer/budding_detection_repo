#!/usr/bin/env bash
#SBATCH --job-name=tap_tophat_ov
#SBATCH --partition=regularshort
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --export=ALL

# ==============================================================================
# TAP residual + top-hat filter comparison (steps 3 + 5 only)
# ==============================================================================
#
# Same as production TAP residual except Gaussian blur → white top-hat (size 42).
# Isolated OUT directory; scores budding metrics vs manual labels for all movies.
#
#   sbatch slurm/run_tap_residual_tophat_overlay.sh
#
# Outputs:
#   OUT/evaluation_metrics.json          — cross-movie R/P/F1 + per-movie TP/FN/FP
#   OUT/tap_residual_tophat_overlay_manifest.json
#   OUT/eval_movN/budding_regions/budding_regions_overlay.tif
#   OUT/eval_movN/annotations/budding_visualization.tif
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"

SCRATCH_SLURM_LOGS="/scratch/${USER}/runtime_data/yeast/slurm_logs"
mkdir -p "$SCRATCH_SLURM_LOGS"

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"

EXPERIMENT_DIR="${EXPERIMENT_DIR:-/scratch/${USER}/runtime_data/yeast/experiments/delta_1_27206857}"
OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/tap_residual_tophat_overlay/run_${SLURM_JOB_ID:-local}}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"
MOV_SUFFIX="${MOV_SUFFIX:-}"
MOVIES="${MOVIES:-mov1 mov2 mov3 mov4 mov5 mov6}"
TOPHAT_SIZE="${TOPHAT_SIZE:-42}"
MAX_DIST="${MAX_DIST:-10.0}"
MAX_DT="${MAX_DT:-10.0}"
read -r -a MOVIE_ARR <<< "$MOVIES"

_cpus="${SLURM_CPUS_PER_TASK:-8}"
MOVIE_PARALLEL_WORKERS="${MOVIE_PARALLEL_WORKERS:-$(( _cpus / 4 ))}"
(( MOVIE_PARALLEL_WORKERS < 1 )) && MOVIE_PARALLEL_WORKERS=1
(( MOVIE_PARALLEL_WORKERS > 6 )) && MOVIE_PARALLEL_WORKERS=6

CMD=(
  python -m experiments.run_tap_residual_tophat_overlay
  --experiment-dir "$EXPERIMENT_DIR"
  --out "$OUT_ROOT"
  --delta-pattern "$DELTA_PATTERN"
  --mov-suffix "$MOV_SUFFIX"
  --movies "${MOVIE_ARR[@]}"
  --tophat-size "$TOPHAT_SIZE"
  --max-dist "$MAX_DIST"
  --max-dt "$MAX_DT"
  --movie-parallel-workers "$MOVIE_PARALLEL_WORKERS"
)

echo "================================================================================"
echo "TAP residual + top-hat overlay experiment"
echo "================================================================================"
echo "Host:     $(hostname)"
echo "Job ID:   ${SLURM_JOB_ID:-local}"
echo "Date:     $(date)"
echo "Python:   $(python --version 2>&1)"
echo "EXPERIMENT_DIR (read-only features): $EXPERIMENT_DIR"
echo "OUT_ROOT (isolated writes):          $OUT_ROOT"
echo "DELTA_PATTERN: $DELTA_PATTERN"
echo "MOVIES:        ${MOVIE_ARR[*]}"
echo "TOPHAT_SIZE:   $TOPHAT_SIZE"
echo "MAX_DIST:      $MAX_DIST"
echo "MAX_DT:        $MAX_DT"
echo "MOVIE_PARALLEL_WORKERS: $MOVIE_PARALLEL_WORKERS"
echo ""
echo "Command: ${CMD[*]}"
echo ""

"${CMD[@]}"

echo ""
echo "================================================================================"
echo "BUD METRICS SUMMARY (all movies)"
echo "================================================================================"
if [[ -f "${OUT_ROOT}/evaluation_metrics.json" ]]; then
  python - <<PY
import json
from pathlib import Path

row = json.loads(Path("${OUT_ROOT}/evaluation_metrics.json").read_text())
movies = "${MOVIES}".split()

def f1(r, p):
    if r != r or p != p:
        return float("nan")
    d = r + p
    return 0.0 if d <= 0 else 2 * r * p / d

print(f"Aggregate: R_macro={row['R_macro']:.3f} P_macro={row['P_macro']:.3f} "
      f"R_micro={row['R_micro']:.3f} P_micro={row['P_micro']:.3f} "
      f"F1_micro={row.get('F1_micro', f1(row['R_micro'], row['P_micro'])):.3f}")
print(f"           TP={row['true_positives']} FN={row['false_negatives']} FP={row['false_positives']} "
      f"R_min={row['R_min']:.3f} P_min={row['P_min']:.3f}")
print("")
for movie in movies:
    print(f"  {movie}: recall={row.get(f'{movie}_recall', float('nan')):.3f} "
          f"precision={row.get(f'{movie}_precision', float('nan')):.3f} "
          f"TP={row.get(f'{movie}_tp', 0)} FN={row.get(f'{movie}_fn', 0)} FP={row.get(f'{movie}_fp', 0)}")
PY
else
  echo "evaluation_metrics.json not found under ${OUT_ROOT}"
fi
echo ""
echo "Finished: $(date)"
echo "Metrics:  ${OUT_ROOT}/evaluation_metrics.json"
echo "Manifest: ${OUT_ROOT}/tap_residual_tophat_overlay_manifest.json"
echo "Log:      ${SCRATCH_SLURM_LOGS}/${SLURM_JOB_NAME:-tap_tophat_ov}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
