#!/usr/bin/env bash
# Offline smoke test: package layout, pytest, config dry-run (no GPU/data required).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "${REPO_ROOT}/repro.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/repro.env"
fi

export BUDDING_DETECTION_ROOT="${BUDDING_DETECTION_ROOT:-$REPO_ROOT}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
export PYTHONPATH="${BUDDING_DETECTION_ROOT}:${BUDDING_DETECTION_ROOT}/pipeline/lineages:${PYTHONPATH:-}"

if [[ -f "/scratch/${USER}/venv/budding_detection_repro/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "/scratch/${USER}/venv/budding_detection_repro/bin/activate"
elif [[ -f "${BUDDING_VENV:-}/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${BUDDING_VENV}/bin/activate"
fi

echo "== Package layout =="
for path in \
  pipeline/main.py \
  configs/pipeline_config_repro_base.yaml \
  pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml \
  slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh \
  scripts/validate_user_inputs.py \
  setup.sh; do
  [[ -f "$path" ]] || { echo "Missing required file: $path"; exit 1; }
  echo "  OK $path"
done

echo ""
echo "== Generate mov configs (dry) =="
python scripts/generate_mov_configs.py --data-root "/scratch/${USER}/data/yeast"
for mov in 1 2 3 4 5 6; do
  [[ -f "configs/pipeline_config_repro_mov${mov}.yaml" ]] || exit 1
done
echo "  OK mov configs"

echo ""
echo "== Fixture input validation =="
python scripts/validate_user_inputs.py \
  --data-root "${REPO_ROOT}/fixtures/smoke" \
  --validation-root "${REPO_ROOT}/fixtures/smoke" \
  --tarrow-dir "${REPO_ROOT}/fixtures/smoke/tarrow_model"

echo ""
echo "== Pytest (thesis + repro) =="
python -m pytest tests/test_thesis_inference_lomo.py tests/test_thesis_e2e_metrics.py tests/test_repro_smoke.py -q

echo ""
echo "== Suite config load =="
python - <<'PY'
from pathlib import Path
from mother_assignment.thesis_results.config import load_thesis_config

cfg_path = Path("pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml")
cfg = load_thesis_config(cfg_path)
assert cfg.data.delta_pattern == "repro"
assert "crop_percentile" in cfg.data.crop_detail_roots
print("  OK config:", cfg.name)
PY

echo ""
echo "Smoke test complete."
