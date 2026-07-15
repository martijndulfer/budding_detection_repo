#!/usr/bin/env bash
# Submit end-to-end reproduction: pipeline bootstrap (steps 1–5) + thesis_results_suite.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "${REPO_ROOT}/repro.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/repro.env"
fi

export BUDDING_DETECTION_ROOT="${BUDDING_DETECTION_ROOT:-$REPO_ROOT}"
export DELTA_PATTERN="${DELTA_PATTERN:-repro}"
export SUITE_CONFIG="${SUITE_CONFIG:-${BUDDING_DETECTION_ROOT}/pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml}"

python scripts/validate_user_inputs.py

python scripts/generate_mov_configs.py --config-dir "${BUDDING_DETECTION_ROOT}"

echo "Submitting SLURM job: slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh"
sbatch slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh
