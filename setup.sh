#!/usr/bin/env bash
# Create venv + scratch directory layout for public reproduction on Habrok.
#
# Usage (login node or interactive):
#   cd public_repro
#   cp repro.env.example repro.env   # edit paths if needed
#   bash setup.sh
#
# Optional SLURM submission (longer install, more memory):
#   sbatch setup.sh

#SBATCH --job-name=repro_setup
#SBATCH --partition=regularshort
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/repro_setup_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/repro_setup_%j.log
#SBATCH --export=ALL

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${REPO_ROOT}/repro.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/repro.env"
fi

export BUDDING_DETECTION_ROOT="${BUDDING_DETECTION_ROOT:-$REPO_ROOT}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}/runtime_data/yeast}"
export BUDDING_DATA_ROOT="${BUDDING_DATA_ROOT:-/scratch/${USER}/data/yeast}"
export BUDDING_VALIDATION_DATA_ROOT="${BUDDING_VALIDATION_DATA_ROOT:-$BUDDING_DATA_ROOT}"
export BUDDING_VENV="${BUDDING_VENV:-/scratch/${USER}/venv/budding_detection_repro}"
export PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/repro_production}"
export CROP_RUN_ROOT="${CROP_RUN_ROOT:-${SCRATCH_ROOT}/crop_detail_threshold/run_repro}"

mkdir -p "${SCRATCH_ROOT}/slurm_logs"
mkdir -p "${SCRATCH_ROOT}/thesis_results"
mkdir -p "${SCRATCH_ROOT}/experiments"
mkdir -p "${SCRATCH_ROOT}/crop_detail_threshold"
mkdir -p "${PRODUCTION_EXPERIMENT_DIR}"
mkdir -p "${CROP_RUN_ROOT}"
mkdir -p "${BUDDING_DATA_ROOT}"

if [[ -f "${HOME}/.bashrc" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.bashrc"
fi

if command -v module >/dev/null 2>&1; then
  module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || module load Python || true
  module load GCCcore/10.2.0 2>/dev/null || true
  module load CUDA/12.6.0 2>/dev/null || true
fi

echo "================================================================================"
echo "Public reproduction setup"
echo "================================================================================"
echo "Repo:              ${BUDDING_DETECTION_ROOT}"
echo "Venv:              ${BUDDING_VENV}"
echo "Scratch:           ${SCRATCH_ROOT}"
echo "Movies:            ${BUDDING_DATA_ROOT}/mov{1..6}.tif"
echo "Annotations:       ${BUDDING_VALIDATION_DATA_ROOT}/mov_{1..6}/"
echo "Production exp:    ${PRODUCTION_EXPERIMENT_DIR}"
echo "Crop run root:     ${CROP_RUN_ROOT}"
echo ""

if [[ -d "${BUDDING_VENV}" ]]; then
  echo "Removing existing venv at ${BUDDING_VENV}"
  rm -rf "${BUDDING_VENV}"
fi

python -m venv "${BUDDING_VENV}"
# shellcheck source=/dev/null
source "${BUDDING_VENV}/bin/activate"
pip install --upgrade pip setuptools wheel
pip install -r "${BUDDING_DETECTION_ROOT}/requirements.txt"

mkdir -p "${BUDDING_DETECTION_ROOT}/external"
if [[ ! -d "${BUDDING_DETECTION_ROOT}/external/tarrow" ]]; then
  git clone https://github.com/weigertlab/tarrow.git "${BUDDING_DETECTION_ROOT}/external/tarrow"
  sed -i '/^\s*verbose=False,/d' "${BUDDING_DETECTION_ROOT}/external/tarrow/scripts/train.py" || true
  sed -i '/^\s*verbose=False,/d' "${BUDDING_DETECTION_ROOT}/external/tarrow/tarrow/models/model.py" || true
fi

export PYTHONPATH="${BUDDING_DETECTION_ROOT}:${BUDDING_DETECTION_ROOT}/pipeline/lineages:${PYTHONPATH:-}"

python "${BUDDING_DETECTION_ROOT}/scripts/generate_mov_configs.py" \
  --config-dir "${BUDDING_DETECTION_ROOT}" \
  --data-root "${BUDDING_DATA_ROOT}"

python - <<'PY'
import importlib
mods = ["torch", "tarrow", "trackpy", "cellpose", "pipeline.main"]
for name in mods:
    importlib.import_module(name)
print("Core imports OK")
PY

cat > "${BUDDING_VENV}/activate_repro_env.sh" <<EOF
#!/usr/bin/env bash
if command -v module >/dev/null 2>&1; then
  module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || module load Python || true
  module load GCCcore/10.2.0 2>/dev/null || true
  module load CUDA/12.6.0 2>/dev/null || true
fi
source "${BUDDING_VENV}/bin/activate"
export BUDDING_DETECTION_ROOT="${BUDDING_DETECTION_ROOT}"
export SCRATCH_ROOT="${SCRATCH_ROOT}"
export BUDDING_DATA_ROOT="${BUDDING_DATA_ROOT}"
export BUDDING_VALIDATION_DATA_ROOT="${BUDDING_VALIDATION_DATA_ROOT}"
export PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR}"
export CROP_RUN_ROOT="${CROP_RUN_ROOT}"
export PYTHONPATH="${BUDDING_DETECTION_ROOT}:${BUDDING_DETECTION_ROOT}/pipeline/lineages:\${PYTHONPATH:-}"
echo "Repro environment activated"
EOF
chmod +x "${BUDDING_VENV}/activate_repro_env.sh"

echo ""
echo "Setup complete."
echo "  source ${BUDDING_VENV}/activate_repro_env.sh"
echo "  source ${BUDDING_DETECTION_ROOT}/repro.env"
echo "  bash bin/smoke_test.sh"
echo "  sbatch slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh"
