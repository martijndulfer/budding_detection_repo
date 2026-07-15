#!/usr/bin/env bash
# Render thesis figures from a completed suite output tree.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "${REPO_ROOT}/repro.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/repro.env"
fi

export BUDDING_DETECTION_ROOT="${BUDDING_DETECTION_ROOT:-$REPO_ROOT}"
export PYTHONPATH="${BUDDING_DETECTION_ROOT}:${BUDDING_DETECTION_ROOT}/pipeline/lineages:${PYTHONPATH:-}"

THESIS_SUITE_OUT="${1:-${THESIS_SUITE_OUT:-}}"
if [[ -z "$THESIS_SUITE_OUT" ]]; then
  echo "Usage: bin/render_figures.sh <path/to/experiment_*/suite>"
  echo "   or: THESIS_SUITE_OUT=... bin/render_figures.sh"
  exit 1
fi

SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/repro_production}"
CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_repro}"
BUDDING_DATA_ROOT="${BUDDING_DATA_ROOT:-/scratch/${USER}/data/yeast}"
BUDDING_VALIDATION_DATA_ROOT="${BUDDING_VALIDATION_DATA_ROOT:-$BUDDING_DATA_ROOT}"
DELTA_PATTERN="${DELTA_PATTERN:-repro}"

HEADLINE_CROP="${HEADLINE_CROP:-crop_percentile}"
HEADLINE_TRACK="${HEADLINE_TRACK:-merged}"
HEADLINE_MODEL="${HEADLINE_MODEL:-pseudo_extra_trees_q50}"

FIGURES_OUT="${FIGURES_OUT:-${THESIS_SUITE_OUT}/figures_repro}"
mkdir -p "$FIGURES_OUT"

PRED_CSV="${THESIS_SUITE_OUT}/${HEADLINE_CROP}/tracks_${HEADLINE_TRACK}/models/${HEADLINE_MODEL}/inference/heldout_bundle_predictions.csv"
CAND_CSV="${THESIS_SUITE_OUT}/${HEADLINE_CROP}/tracks_${HEADLINE_TRACK}/features/candidates_labelled.csv"
EVAL_DIR="${PRODUCTION_EXPERIMENT_DIR}/eval_mov1"
ANCHORS="${BUDDING_VALIDATION_DATA_ROOT}/mov_1/bud_mother_rois_propagated_long.csv"
if [[ ! -f "$ANCHORS" && -f "${BUDDING_VALIDATION_DATA_ROOT}/validation/mov1/bud_mother_rois_propagated_long.csv" ]]; then
  ANCHORS="${BUDDING_VALIDATION_DATA_ROOT}/validation/mov1/bud_mother_rois_propagated_long.csv"
fi

echo "Suite output:  $THESIS_SUITE_OUT"
echo "Figures out:   $FIGURES_OUT"
echo "Headline:      ${HEADLINE_CROP} / ${HEADLINE_TRACK} / ${HEADLINE_MODEL}"

python scripts/render_experiments_bud_validation_figure.py \
  --eval-dir "$EVAL_DIR" \
  --raw-movie "${BUDDING_DATA_ROOT}/mov1.tif" \
  --anchors-csv "$ANCHORS" \
  --out "${FIGURES_OUT}/experiments_bud_validation.png"

python scripts/render_experiments_mother_validation_figure.py \
  --experiment-dir "$PRODUCTION_EXPERIMENT_DIR" \
  --predictions-csv "$PRED_CSV" \
  --data-root "$BUDDING_DATA_ROOT" \
  --out "${FIGURES_OUT}/experiments_mother_validation.png"

python scripts/make_error_audit_real_figure.py \
  --crop-run-root "$CROP_RUN_ROOT" \
  --crop-detail "$HEADLINE_CROP" \
  --predictions-csv "$PRED_CSV" \
  --candidates-csv "$CAND_CSV" \
  --config-dir configs \
  --delta-pattern "$DELTA_PATTERN" \
  --png "${FIGURES_OUT}/error_audit_real.png" \
  --pdf "${FIGURES_OUT}/error_audit_real.pdf"

python scripts/make_feature_family_visuals.py \
  --eval-dir "$EVAL_DIR" \
  --raw-movie-dir "$BUDDING_DATA_ROOT" \
  --candidates "$CAND_CSV" \
  --crop-run-root "$CROP_RUN_ROOT" \
  --crop-detail "$HEADLINE_CROP" \
  --auto-select \
  --gt-mother \
  --out "${FIGURES_OUT}/feature_families"

python scripts/make_ee6_gt_vs_other_boxplots.py \
  --experiment-root "$PRODUCTION_EXPERIMENT_DIR" \
  --candidates-csv "$CAND_CSV" \
  --crop-run-root "$CROP_RUN_ROOT" \
  --crop-detail "$HEADLINE_CROP" \
  --out "${FIGURES_OUT}/ee6_boxplots"

echo "Figure render pass finished (see ${FIGURES_OUT})."
