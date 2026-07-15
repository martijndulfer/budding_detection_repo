#!/usr/bin/env bash
#SBATCH --job-name=tap_v2_xsect
#SBATCH --time=04:00:00
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=8
#SBATCH --partition=regularshort
#SBATCH --export=ALL
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# TAP v2 tracks + intersected production masks → Steps 6-8 (production bundle)
# ==============================================================================
#
# For each TAP v2 detection (trackpy joint winner tracks/regions.csv), replace
# the mask with the pixel intersection against the same-frame production pipeline
# mask with the largest overlap. Segmentation is frozen from production.
#
# Evaluates the existing pairwise_logreg model bundle (old_bundle).
#
# Usage:
#   sbatch scripts/slurm_tap_v2_intersect_masks_infer.sh delta_1
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "TAP V2 TRACKS + PIPELINE MASK INTERSECTION → STEPS 6-8 (PRODUCTION BUNDLE)"
echo "================================================================================"
echo "Job ID:   ${SLURM_JOB_ID:-local}"
echo "Job Name: ${SLURM_JOB_NAME:-tap_v2_xsect}"
echo "Node:     ${SLURM_NODELIST:-local}"
echo "Started:  $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true
module load GCCcore/10.2.0 2>/dev/null || true
source "/scratch/${USER}/venv/budding_detection/bin/activate"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
BEST_WINNERS_JSON="${BEST_WINNERS_JSON:-${SCRATCH_ROOT}/tap_residual_sweep/v2/phase_trackpy_joint/best_winners.json}"
PRODUCTION_EXPERIMENT_DIR="${PRODUCTION_EXPERIMENT_DIR:-${SCRATCH_ROOT}/experiments/delta_1_27206857}"
PRODUCTION_BUNDLE="${PRODUCTION_BUNDLE:-${PRODUCTION_EXPERIMENT_DIR}/pairwise_logreg/model_bundle.joblib}"

RUN_DIR="${SCRATCH_ROOT}/tmp/tap_v2_intersect_${SLURM_JOB_ID:-local_$$}"
SCRATCH_EXPERIMENT_DIR="$RUN_DIR/experiment"
OVERLAY_CONFIG_DIR="$RUN_DIR/overlay_configs"
ACTIVE_CONFIG_LIST="$RUN_DIR/active_overlay_configs.txt"
RESULTS_DIR="$RUN_DIR/results/infer"

mkdir -p "$RUN_DIR" "$OVERLAY_CONFIG_DIR" "$RESULTS_DIR" "${SCRATCH_ROOT}/slurm_logs"

ALL_MOVIE_CONFIGS=(
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
  "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)
BASE_CONFIG_FILES=()
for cfg in "${ALL_MOVIE_CONFIGS[@]}"; do
  if [[ -f "$cfg" ]]; then
    BASE_CONFIG_FILES+=("$cfg")
    echo "  ✓ Movie config: $cfg"
  fi
done
if [[ ${#BASE_CONFIG_FILES[@]} -lt 1 ]]; then
  echo "ERROR: No movie configs found"
  exit 1
fi

echo ""
echo "Configuration:"
echo "  BEST_WINNERS_JSON     = $BEST_WINNERS_JSON"
echo "  PRODUCTION_EXPERIMENT = $PRODUCTION_EXPERIMENT_DIR (masks + seg source, read-only)"
echo "  PRODUCTION_BUNDLE     = $PRODUCTION_BUNDLE"
echo "  SCRATCH_EXPERIMENT    = $SCRATCH_EXPERIMENT_DIR"
echo "  RUN_DIR               = $RUN_DIR"
echo ""

# ------------------------------------------------------------------------------
echo "[Progress][Stage] START PHASE 0 — intersect masks + scratch eval setup"
echo "--------------------------------------------------------------------------------"
SETUP_ARGS=(
  --best-winners-json "$BEST_WINNERS_JSON"
  --scratch-experiment-dir "$SCRATCH_EXPERIMENT_DIR"
  --overlay-config-dir "$OVERLAY_CONFIG_DIR"
)
for cfg in "${BASE_CONFIG_FILES[@]}"; do
  SETUP_ARGS+=(--movie-config "$cfg")
done
python -m pipeline.experiments.tap_residual_sweep.setup_intersect_eval "${SETUP_ARGS[@]}" | tee "$RUN_DIR/setup_summary.json"

CONFIG_FILES=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CONFIG_FILES+=("$line")
done < <(find "$OVERLAY_CONFIG_DIR" -maxdepth 1 -name '*.tap_v2_intersect.yaml' | sort)
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_CONFIG_LIST"

echo ""
echo "MASK INTERSECTION SUMMARY (per movie):"
python - <<PY
import json
from pathlib import Path
setup = json.loads(Path(r"$SCRATCH_EXPERIMENT_DIR/tap_v2_intersect_setup.json").read_text(encoding="utf-8"))
print(f"{'movie':<6} {'detections':>10} {'intersected':>12} {'fallback':>10} {'mean|∩|/tap':>12}")
print("-" * 54)
tot_d = tot_i = tot_f = 0
ratios = []
for m in setup.get("movies", []):
    s = m.get("intersect", {})
    d = int(s.get("n_detections", 0))
    i = int(s.get("n_intersected", 0))
    f = int(s.get("n_fallback_tap", 0))
    r = s.get("mean_intersection_over_tap_area")
    rtxt = f"{r:.3f}" if r is not None and r == r else "n/a"
    print(f"{m['movie']:<6} {d:>10} {i:>12} {f:>10} {rtxt:>12}")
    tot_d += d
    tot_i += i
    tot_f += f
    if r is not None and r == r:
        ratios.append(float(r))
print("-" * 54)
mean_r = sum(ratios) / len(ratios) if ratios else float("nan")
print(f"{'ALL':<6} {tot_d:>10} {tot_i:>12} {tot_f:>10} {mean_r:>12.3f}")
PY

echo "[Progress][Stage] DONE PHASE 0"
echo ""

# ------------------------------------------------------------------------------
echo "[Progress][Stage] START PHASE 1 — candidate features + Steps 6-8 (production bundle)"
echo "--------------------------------------------------------------------------------"
infer_total=${#CONFIG_FILES[@]}
infer_idx=0
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
  infer_idx=$((infer_idx + 1))
  echo "[Progress][Infer] $(( infer_idx * 100 / infer_total ))% (${infer_idx}/${infer_total})"
  BASENAME=$(basename "$CONFIG_FILE")
  INFER_CFG="$RUN_DIR/infer_configs/${BASENAME%.yaml}.infer.yaml"
  mkdir -p "$RUN_DIR/infer_configs"

  python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CFG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = dict(cfg.get("lineage") or {})
lineage["mother_model_type"] = "pairwise_logreg"
lineage["model_bundle_path"] = str(Path(r"$PRODUCTION_BUNDLE").resolve())
lineage["pretrained_bundles_dir"] = None
cfg["lineage"] = lineage
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Wrote inference config: {dst}")
PY

  echo "  [1/2] build_feature_tables_from_config"
  python - <<PY
import json
import os
from pathlib import Path
from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2

config_path = Path(r"$INFER_CFG")
cfg = load_pipeline_config(config_path)
exp_dir = Path(os.path.expandvars(str(cfg.tarrow.experiment_dir)))
input_stem = Path(os.path.expandvars(str(cfg.input_data))).stem.replace(".", "_")
eval_dir = exp_dir / f"eval_{input_stem}"
lineage_dir = eval_dir / "lineages"
lineage_dir.mkdir(parents=True, exist_ok=True)

def _expand(p):
    return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))

image_movie = _expand(cfg.input_data_segmentation or cfg.input_data)
movie_cfg = {
    "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
    "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
    "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
    "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
    "image_movie_tif": image_movie,
}
exp_cfg = {
    "seed": cfg.seed,
    "manual_event_col": "event_id",
    "manual_mother_col": "manual_mother_cell_id",
    "manual_duplicate_keep": "last",
    "image_channel_index": int(cfg.lineage.mother_image_channel_index),
    "raw_movies": {input_stem: movie_cfg},
    "candidate_generation": {
        "mode": str(cfg.lineage.candidate_generation_mode),
        "max_candidates": int(cfg.lineage.max_final_candidates),
        "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
        "candidate_frame_pad": int(cfg.lineage.candidate_frame_pad),
        "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": int(cfg.lineage.mother_candidate_band_dilation_cap_iters),
        "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
    },
    "feature_build": {"drop_missing_manual_candidates": False, "verbose_candidate_recall": True},
    "interpretable_features": {"force_include_manual_mother": False},
}
features_df = iv2.build_feature_tables_from_config(exp_cfg, movies=[input_stem])
features_df.to_csv(lineage_dir / "interpretable_candidates_unlabelled.csv", index=False)
step6_cache = lineage_dir / "run_config.yaml"
if step6_cache.exists():
    step6_cache.unlink()
summary = {"movie": input_stem, "n_rows": int(len(features_df))}
(lineage_dir / "candidate_generation_preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

  echo "  [2/2] python -m pipeline.main_lineage_assignment"
  EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
print((load_yaml_config(Path(r"$INFER_CFG")).get("tarrow") or {})["experiment_dir"])
PY
)
  python -m pipeline.main_lineage_assignment --config "$INFER_CFG" --experiment-dir "$EXPERIMENT_DIR"

  python - <<PY
import shutil
from pathlib import Path
from pipeline.config import load_yaml_config

cfg = load_yaml_config(Path(r"$INFER_CFG"))
input_stem = Path(str(cfg["input_data"])).stem.replace(".", "_")
exp_dir = Path(str((cfg.get("tarrow") or {})["experiment_dir"]))
eval_dir = exp_dir / f"eval_{input_stem}"
src = None
for candidate in (eval_dir / "step8_validation", eval_dir / "step8_mother_ranker_validation"):
    if candidate.is_dir():
        src = candidate
        break
if src is None:
    raise FileNotFoundError(f"No Step 8 dir under {eval_dir}")
dst = Path(r"$RESULTS_DIR") / f"eval_{input_stem}"
dst.mkdir(parents=True, exist_ok=True)
for path in src.iterdir():
    if path.is_file():
        shutil.copy2(path, dst / path.name)
print(f"Copied Step 8: {src} -> {dst}")
PY
done
echo "[Progress][Stage] DONE PHASE 1"
echo ""

# ------------------------------------------------------------------------------
echo "================================================================================"
echo "RESULTS — TAP v2 tracks + pipeline mask intersection + production bundle"
echo "================================================================================"
python "$WORK_DIR/scripts/print_step8_validation_tables.py" "$ACTIVE_CONFIG_LIST"

echo ""
python - <<PY
import json
import pandas as pd
from pathlib import Path

results = Path(r"$RESULTS_DIR")
rows = []
for eval_dir in sorted(results.glob("eval_mov*")):
    scored = eval_dir / "validation_predictions_scored.csv"
    if not scored.exists():
        continue
    df = pd.read_csv(scored)
    labeled = df[pd.to_numeric(df.get("manual_mother_cell_id"), errors="coerce").notna()]
    comparable = labeled[labeled.get("manual_in_candidate_set", False).fillna(False).astype(bool)]
    bud = json.loads((eval_dir / "step8_budding_annotation_validation_summary.json").read_text())
    rows.append({
        "movie": eval_dir.name.replace("eval_", ""),
        "events": int(df["event_id"].nunique()),
        "labeled": len(labeled),
        "acc_all": float(labeled["is_correct"].mean()) if len(labeled) else float("nan"),
        "bud_tp": bud.get("true_positives"),
        "bud_fp": bud.get("false_positives"),
        "bud_fn": bud.get("false_negatives"),
        "bud_R": bud.get("recall"),
        "bud_P": bud.get("precision"),
    })
if not rows:
    print("No Step 8 results found.")
else:
    out = pd.DataFrame(rows)
    print("AGGREGATE METRICS (intersect masks experiment):")
    print(out.round(3).to_string(index=False))
    tp = out["bud_tp"].sum(); fp = out["bud_fp"].sum(); fn = out["bud_fn"].sum()
    w_acc = (out["acc_all"] * out["labeled"]).sum() / out["labeled"].sum()
    print("")
    print(f"ALL mother-ranker AccAll (weighted): {w_acc:.3f}")
    print(f"ALL budding TP={int(tp)} FP={int(fp)} FN={int(fn)} R={tp/(tp+fn):.3f} P={tp/(tp+fp):.3f}")
PY

echo ""
echo "Outputs:"
echo "  Scratch experiment: $SCRATCH_EXPERIMENT_DIR"
echo "  Step 8 copies:      $RESULTS_DIR"
echo "  Setup metadata:     $SCRATCH_EXPERIMENT_DIR/tap_v2_intersect_setup.json"
echo "  Production NOT modified: $PRODUCTION_EXPERIMENT_DIR"
echo ""
echo "Full log: ${SCRATCH_ROOT}/slurm_logs/${SLURM_JOB_NAME:-tap_v2_xsect}_${SLURM_JOB_ID:-local}.log"
echo "================================================================================"
echo "Completed: $(date)"
