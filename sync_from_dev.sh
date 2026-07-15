# Maintainer script: refresh public_repro/ from the development repo.
set -euo pipefail

DEV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPRO="${DEV_ROOT}/public_repro"

mkdir -p "${REPRO}"/{configs,bin,docs,fixtures/smoke,tests}

rsync -a --delete \
  --exclude '__pycache__' --exclude '*.pyc' \
  "${DEV_ROOT}/pipeline/" "${REPRO}/pipeline/"

rsync -a "${DEV_ROOT}/slurm/" "${REPRO}/slurm/"

rsync -a "${DEV_ROOT}/tests/test_thesis_"*.py "${REPRO}/tests/"

cp "${DEV_ROOT}/requirements.txt" "${REPRO}/requirements.txt"
cp "${DEV_ROOT}/configs/pipeline_config_delta_1_base.yaml" \
  "${REPRO}/configs/pipeline_config_repro_base.yaml"

rsync -a \
  --exclude 'review_*.ijm' \
  --exclude 'verify_pipeline_outputs.ijm' \
  --exclude 'README.md' \
  "${DEV_ROOT}/scripts/imagej/" "${REPRO}/scripts/imagej/"

rsync -a \
  "${DEV_ROOT}/scripts/run_thesis_results_suite.py" \
  "${DEV_ROOT}/scripts/render_experiments_bud_validation_figure.py" \
  "${DEV_ROOT}/scripts/render_experiments_mother_validation_figure.py" \
  "${DEV_ROOT}/scripts/render_mother_assignment_error_audit_montage.py" \
  "${DEV_ROOT}/scripts/make_error_audit_real_figure.py" \
  "${DEV_ROOT}/scripts/make_feature_family_visuals.py" \
  "${DEV_ROOT}/scripts/make_ee6_gt_vs_other_boxplots.py" \
  "${DEV_ROOT}/scripts/feature_family_visual_utils.py" \
  "${REPRO}/scripts/"

echo "Synced pipeline, slurm, scripts (incl. imagej macros), and tests into ${REPRO}"
echo "Re-apply repro-specific edits (thesis_results_suite.repro.yaml, _common.sh, setup.sh) if needed."
