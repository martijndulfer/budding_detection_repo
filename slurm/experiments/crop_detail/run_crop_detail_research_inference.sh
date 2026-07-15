#!/usr/bin/env bash
#SBATCH --job-name=crop_research
#SBATCH --partition=regularshort
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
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

# --- defaults: thesis13 crop_otsu existing-features ---
THESIS_ROOT="${THESIS_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/lomo_thesis13_29511456/crop_otsu}"
CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_29497240}"
APPROACH="${APPROACH:-crop_otsu}"
MOTHER_MODEL="${MOTHER_MODEL:-pseudo_extra_trees_q50}"
BUNDLE_PATH="${BUNDLE_PATH:-}"
BUNDLE_ROOT="${BUNDLE_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/standard_model_bundles_29736448}"
LABELLED_CSV="${LABELLED_CSV:-${THESIS_ROOT}/features/candidates_labelled.csv}"
OUT_ROOT="${OUT_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/research_inference_${SLURM_JOB_ID:-local}}"
INPUT_MODE="${INPUT_MODE:-existing-features}"

if [[ "$INPUT_MODE" == "existing-features" ]]; then
  CANDIDATES="${CANDIDATES:-${THESIS_ROOT}/features/candidates_labelled.csv}"
  CELL_REGIONS="${CELL_REGIONS:-${OUT_ROOT}/_staging/cell_regions_all.csv}"
  BUD_REGIONS="${BUD_REGIONS:-${OUT_ROOT}/_staging/bud_regions_all.csv}"
  mkdir -p "${OUT_ROOT}/_staging"
  if [[ ! -f "$CELL_REGIONS" || ! -f "$BUD_REGIONS" ]]; then
    python - <<'PY'
import os
from pathlib import Path
import pandas as pd

crop_run = Path(os.environ["CROP_RUN_ROOT"])
approach = os.environ["APPROACH"]
out = Path(os.environ["OUT_ROOT"]) / "_staging"
movies = [f"mov{i}" for i in range(1, 7)]
cell_parts, bud_parts = [], []
for movie in movies:
    ev = crop_run / approach / f"eval_{movie}"
    seg = ev / "segmentation" / "regions.csv"
    be = ev / "annotations" / "budding_annotations.csv"
    if seg.exists():
        df = pd.read_csv(seg)
        df["movie"] = movie
        cell_parts.append(df)
    if be.exists():
        df = pd.read_csv(be)
        df["movie"] = movie
        bud_parts.append(df)
pd.concat(cell_parts, ignore_index=True).to_csv(out / "cell_regions_all.csv", index=False)
pd.concat(bud_parts, ignore_index=True).to_csv(out / "bud_regions_all.csv", index=False)
print("staged", len(cell_parts), "cell files,", len(bud_parts), "bud files")
PY
  fi
  CMD=(
    python "$WORK_DIR/experiments/run_crop_detail_research_inference.py"
    --candidate-features "$CANDIDATES"
    --cell-regions "$CELL_REGIONS"
    --bud-regions "$BUD_REGIONS"
    --out "$OUT_ROOT"
    --mother-model "$MOTHER_MODEL"
    --labelled-csv "$LABELLED_CSV"
    --n-movies "${N_MOVIES:-6}"
  )
  [[ -n "$BUNDLE_PATH" ]] && CMD+=(--bundle-path "$BUNDLE_PATH")
  if [[ "$MOTHER_MODEL" == "supervised_extra_trees" || "$MOTHER_MODEL" == "hybrid_extra_trees_q75" || "$MOTHER_MODEL" == "bundle" ]]; then
    CMD+=(--bundle-root "$BUNDLE_ROOT")
  elif [[ "$MOTHER_MODEL" == "pseudo_extra_trees_q50" && -n "${BUNDLE_ROOT:-}" ]]; then
    CMD+=(--bundle-root "$BUNDLE_ROOT")
  fi
else
  N_MOVIES="${N_MOVIES:-6}"
  MOVIES="${MOVIES:-}"
  CMD=(
    python "$WORK_DIR/experiments/run_crop_detail_research_inference.py"
    --crop-run-root "$CROP_RUN_ROOT"
    --approach "$APPROACH"
    --config-dir "$WORK_DIR/configs"
    --delta-pattern delta_1
    --out "$OUT_ROOT"
    --mother-model "$MOTHER_MODEL"
    --labelled-csv "$LABELLED_CSV"
  )
  if [[ -n "$MOVIES" ]]; then
    CMD+=(--movies $MOVIES)
  else
    CMD+=(--n-movies "$N_MOVIES")
  fi
  [[ -n "$BUNDLE_PATH" ]] && CMD+=(--bundle-path "$BUNDLE_PATH")
  if [[ "$MOTHER_MODEL" == "supervised_extra_trees" || "$MOTHER_MODEL" == "hybrid_extra_trees_q75" || "$MOTHER_MODEL" == "bundle" ]]; then
    CMD+=(--bundle-root "$BUNDLE_ROOT")
  elif [[ "$MOTHER_MODEL" == "pseudo_extra_trees_q50" && -n "${BUNDLE_ROOT:-}" ]]; then
    CMD+=(--bundle-root "$BUNDLE_ROOT")
  fi
fi

if [[ "${SKIP_VALIDATION:-0}" == "1" ]]; then
  CMD+=(--skip-validation)
fi

echo "Research inference: mode=$INPUT_MODE model=$MOTHER_MODEL out=$OUT_ROOT"
"${CMD[@]}"
echo "Done. See $OUT_ROOT/REPORT.md"
