#!/usr/bin/env bash
#SBATCH --job-name=ma_prod_infer
#SBATCH --partition=regularshort
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/ma_prod_infer_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/ma_prod_infer_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Production steps 6–8 inference (main_lineage_assignment)
# ==============================================================================
#
# Default model: pseudo_extra_trees_q50_ee6 (from mother_assignment in base YAML).
# Requires steps 1–5 artifacts and a trained bundle under tarrow.experiment_dir.
#
#   sbatch slurm/pipeline/mother_assignment/infer_steps6_8.sh
#
# Optional:
#   MOVIES="mov1 mov3"
#   MOTHER_MODEL=pseudo_extra_trees_q50_ee6
#   EXPERIMENT_DIR=/scratch/$USER/.../delta_1_27206857
#   MOV_SUFFIX=_edges_found
# ==============================================================================

set -euo pipefail
exec 2>&1

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

JOB_ID="${SLURM_JOB_ID:-local}"
TMP_DIR="${WORK_DIR}/.tmp/ma_prod_infer_${JOB_ID}"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

MOTHER_MODEL="${MOTHER_MODEL:-}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-}"

ma_verify_config
ma_movie_configs
echo ""
echo "Movies: ${MA_MOVIE_CONFIGS[*]}"
echo ""

FAILURES=0
for CONFIG_FILE in "${MA_MOVIE_CONFIGS[@]}"; do
  if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: missing config $CONFIG_FILE"
    FAILURES=$((FAILURES + 1))
    continue
  fi

  BASENAME="$(basename "$CONFIG_FILE" .yaml)"
  INFER_CONFIG="${TMP_DIR}/${BASENAME}.inference.yaml"

  python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CONFIG")
raw = load_yaml_config(src)
raw["mode"] = "inference"
mother_model = r"${MOTHER_MODEL}".strip()
if mother_model:
    raw.setdefault("mother_assignment", {})
    if not isinstance(raw["mother_assignment"], dict):
        raw["mother_assignment"] = {}
    raw["mother_assignment"]["inference_model"] = mother_model
with dst.open("w", encoding="utf-8") as f:
    yaml.safe_dump(raw, f, default_flow_style=False, sort_keys=False)
print(f"Wrote {dst}")
PY

  echo "--------------------------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] Running steps 6–8: $CONFIG_FILE"
  echo "--------------------------------------------------------------------------------"

  if [[ -n "$EXPERIMENT_DIR" ]]; then
    python -m pipeline.main_lineage_assignment \
      --config "$INFER_CONFIG" \
      --experiment-dir "$EXPERIMENT_DIR"
  else
    python -m pipeline.main_lineage_assignment --config "$INFER_CONFIG"
  fi
done

if [[ "$FAILURES" -gt 0 ]]; then
  echo "Completed with $FAILURES config errors."
  exit 1
fi

echo ""
echo "Done. Step 7 figures under each eval_*/visualizations/ (pred raster, confidence bins, metrics)."
echo ""
