#!/usr/bin/env bash
#SBATCH --job-name=crop_phase2_train
#SBATCH --partition=regularshort
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/crop_phase2_train_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/crop_phase2_train_%j.err
#SBATCH --export=ALL

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
mkdir -p "${SCRATCH_ROOT}/slurm_logs"
source "/scratch/${USER}/venv/budding_detection/bin/activate" 2>/dev/null || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

CONFIG_DIR="${CONFIG_DIR:-${WORK_DIR}/configs}"
DELTA_PATTERN="${DELTA_PATTERN:-delta_1}"
BASE_CONFIG="${BASE_CONFIG:-${CONFIG_DIR}/pipeline_config_${DELTA_PATTERN}_base.yaml}"

read -r FEATURE_SET NORMALIZED_FEATURE_SET <<< "$(
  python - <<PY
from pathlib import Path
from pipeline.experiments.crop_detail_threshold.phase_slurm_config import load_phase_run_settings
s = load_phase_run_settings(config_dir=Path(r"${CONFIG_DIR}"), delta_pattern=r"${DELTA_PATTERN}")
print(s.feature_set, s.normalized_feature_set)
PY
)"

LABELLED_CSV="${LABELLED_CSV:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456/crop_otsu/features/candidates_labelled.csv}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/phase2_mother_assignment_models_${SLURM_JOB_ID:-local}}"
MODELS="${MODELS:-all}"
TRAINING_SCHEME="${TRAINING_SCHEME:-lomo}"
SEED="${SEED:-7}"
FEATURE_SET="${FEATURE_SET:-ee_teacher_curated6}"
NORMALIZED_FEATURE_SET="${NORMALIZED_FEATURE_SET:-ee_teacher_curated6_normalized}"
EXTRA_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--smoke-test)
fi

echo "Phase 2 mother-assignment model training"
echo "BASE_CONFIG=$BASE_CONFIG"
echo "LABELLED_CSV=$LABELLED_CSV"
echo "OUT_ROOT=$OUT_ROOT"
echo "MODELS=$MODELS"
echo "TRAINING_SCHEME=$TRAINING_SCHEME"
echo "FEATURE_SET=$FEATURE_SET"
echo "NORMALIZED_FEATURE_SET=$NORMALIZED_FEATURE_SET"

python -m experiments.train_crop_detail_mother_assignment_models \
  --labelled-csv "$LABELLED_CSV" \
  --out-root "$OUT_ROOT" \
  --approach crop_otsu \
  --models $MODELS \
  --training-scheme "$TRAINING_SCHEME" \
  --feature-set "$FEATURE_SET" \
  --normalized-feature-set "$NORMALIZED_FEATURE_SET" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}"

echo "Done."
echo "Report: $OUT_ROOT/REPORT.md"
