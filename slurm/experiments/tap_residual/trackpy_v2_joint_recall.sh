#!/usr/bin/env bash
# Submit TrackPy sweeps for v2 joint + recall baseline anchors.

set -euo pipefail

V2="${V2:-/scratch/${USER}/runtime_data/yeast/tap_residual_sweep/v2}"
SCRIPT="${BUDDING_DETECTION_ROOT:-${HOME}/budding_detection}/slurm/experiments/tap_residual/sweep_v2.sh"

submit_trackpy() {
  local tag="$1"
  local anchor="$2"
  sbatch --export=ALL,PHASE=trackpy,TRACKPY_PHASE_DIR="phase_trackpy_${tag}",ANCHOR_TRIAL_DIR="${anchor}",OUT="${V2}" "${SCRIPT}"
}

echo "Submitting joint TrackPy (trial_001)..."
submit_trackpy joint "${V2}/phase_baseline/trial_001"
echo "Submitting recall TrackPy (trial_005)..."
submit_trackpy recall "${V2}/phase_baseline/trial_005"
