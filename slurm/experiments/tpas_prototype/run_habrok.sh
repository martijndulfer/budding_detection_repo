#!/usr/bin/env bash
#SBATCH --job-name=tpas_proto
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# TPAS prototype on Habrok — isolated from pipeline.
#
# Submit:
#   MODE=synthetic sbatch slurm/experiments/tpas_prototype/run_habrok.sh
#   MODE=mov1      sbatch slurm/experiments/tpas_prototype/run_habrok.sh
#   MODE=mov1 EPOCHS=10 CENTER_FRAME=91 CROP_HALF=128 sbatch ...
#
# Installs from bundle if experiments/tpas_prototype/ is missing (tapauslogreg).

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TPAS PROTOTYPE (HABROK)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

mkdir -p "/scratch/${USER}/runtime_data/yeast/slurm_logs"

REPO_ROOT="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1

MODE="${MODE:-mov1}"
INSTALL_IF_MISSING="${INSTALL_IF_MISSING:-1}"

REPRO="$REPO_ROOT/scripts/reproduce_tpas_prototype_habrok.sh"
if [[ ! -f "$REPRO" ]]; then
  echo "Missing $REPRO — copy scripts/reproduce_tpas_prototype_habrok.sh to the repo." >&2
  exit 1
fi

if [[ "$INSTALL_IF_MISSING" == "1" && ! -f "$REPO_ROOT/experiments/tpas_prototype/run.py" ]]; then
  echo "TPAS prototype not found — installing from bundle..."
  bash "$REPRO" --install
fi

case "$MODE" in
  synthetic)
    bash "$REPRO" --run-synthetic
    ;;
  mov1|movie)
    bash "$REPRO" --run-mov1
    ;;
  test)
    bash "$REPRO" --test
    ;;
  all)
    bash "$REPRO" --install --test --run-synthetic
    ;;
  *)
    echo "Unknown MODE=$MODE (use synthetic, mov1, test, all)" >&2
    exit 1
    ;;
esac

echo ""
echo "Finished: $(date)"
echo "Log: /scratch/${USER}/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME:-tpas_proto}_${SLURM_JOB_ID:-local}.log"
