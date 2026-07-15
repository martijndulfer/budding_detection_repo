#!/usr/bin/env bash
#SBATCH --time=48:00:00
#SBATCH --mem=96gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=sweep_winner
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Sweep-winner inference + LOMO evaluation (mov1-6)
# ==============================================================================
#
# What this script does
# ---------------------
# 1) Builds per-movie winner-overlaid YAMLs from sweep outputs.
# 2) Runs Steps 1-5 and applies postfilter on mov1-6.
# 3) Optionally runs inference-only Step 6-8 and/or LOMO training/evaluation.
# 4) Exports Step 8 validation artifacts and bootstrap confidence intervals.
#
# Usage
# -----
#   sbatch scripts/slurm_run_sweep_winner_inference_lomo.sh
#   PHASE=infer sbatch scripts/slurm_run_sweep_winner_inference_lomo.sh delta_1
#   PHASE=lomo  sbatch scripts/slurm_run_sweep_winner_inference_lomo.sh delta_1
#
# Inputs
# ------
# - Movie configs:
#   configs/pipeline_config_<DELTA_PATTERN>_mov{1..6}<MOV_SUFFIX>.yaml
# - Winner configs:
#   TRACKPY_CONFIG (phase_trackpy_mo/best_joint/best_config.json)
#   POSTFILTER_JSON (postfilter_joint/phase_postfilter/best_params.json)
# - Experiments config:
#   pipeline/lineages/mother_assignment/experiments_config_sweep_winner_lomo.json
#
# PHASE behavior
# --------------
#   all   : Steps 1-5 + postfilter + inference (6-8) + LOMO train/eval (default)
#   infer : Steps 1-5 + postfilter + inference (6-8) with pretrained bundles
#   lomo  : Steps 1-5 + postfilter + LOMO train + Step 6-8 with LOMO bundles
#
# Environment overrides
# ---------------------
#   SWEEP_ROOT, TRACKPY_CONFIG, POSTFILTER_JSON
#   FORCE_RERUN_BUDSEG=1   - clear budding + segmentation + lineage caches before Phase A
#   USE_CENTROID_ANCHOR_LABELS=1
#   CENTROID_ANCHORS_CSV=/path/to/shared_anchor.csv
#   BOOTSTRAP_N=2000
#
# Outputs
# -------
# - Scratch run artifacts under:
#   /scratch/$USER/runtime_data/yeast/tmp/sweep_winner_run_<jobid>/
# - LOMO bundles/metrics under output_dir resolved from experiments config.
# - SLURM log:
#   /scratch/$USER/runtime_data/yeast/slurm_logs/sweep_winner_<jobid>.log
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "SWEEP WINNER: INFERENCE + LOMO EVALUATION"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo ""

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0

source "/scratch/${USER}/venv/budding_detection/bin/activate"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

DELTA_PATTERN="${1:-delta_1}"
MOV_SUFFIX="${2:-}"
PHASE="${PHASE:-all}"
BOOTSTRAP_N="${BOOTSTRAP_N:-2000}"
FORCE_RERUN_BUDSEG="${FORCE_RERUN_BUDSEG:-1}"
USE_CENTROID_ANCHOR_LABELS="${USE_CENTROID_ANCHOR_LABELS:-1}"
CENTROID_ANCHORS_CSV="${CENTROID_ANCHORS_CSV:-}"

SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"
SWEEP_ROOT="${SWEEP_ROOT:-${SCRATCH_ROOT}/bud_detection_sweep/mov16_v1}"
TRACKPY_CONFIG="${TRACKPY_CONFIG:-${SWEEP_ROOT}/phase_trackpy_mo/best_joint/best_config.json}"
POSTFILTER_JSON="${POSTFILTER_JSON:-${SWEEP_ROOT}/postfilter_joint/phase_postfilter/best_params.json}"
EXPERIMENTS_CONFIG="${EXPERIMENTS_CONFIG:-$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config_sweep_winner_lomo.json}"

RUN_DIR="${SCRATCH_ROOT}/tmp/sweep_winner_run_${SLURM_JOB_ID:-local_$$}"
WINNER_CONFIG_DIR="$RUN_DIR/winner_configs"
MANIFEST_PATH="$RUN_DIR/lomo_manifest.json"
FEATURES_CONFIG_JSON="$RUN_DIR/interpretable_features_config.json"
MISSING_CONFIGS_LIST="$RUN_DIR/missing_step15_configs.txt"
LOCK_DIR="${SCRATCH_ROOT}/locks"
LOCK_KEY="${DELTA_PATTERN}${MOV_SUFFIX}"
LOCK_FILE="${LOCK_DIR}/sweep_winner_${LOCK_KEY}.lock"

mkdir -p "$RUN_DIR" "$WINNER_CONFIG_DIR" "$LOCK_DIR" "/scratch/${USER}/runtime_data/yeast/slurm_logs"

# Serialize runs that touch the same eval_* tree to avoid cross-job invalidation.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "ERROR: Another sweep_winner job is already using lock: $LOCK_FILE"
  echo "Hint: concurrent runs on the same delta/movies can delete each other's annotations."
  echo "Wait for the other job to finish or run with a different DELTA_PATTERN/MOV_SUFFIX."
  exit 1
fi
echo "Acquired lock: $LOCK_FILE"

should_run() {
  local target="$1"
  [[ "$PHASE" == "all" || "$PHASE" == "$target" ]]
}

STAGE_NAMES=()
if [[ "$FORCE_RERUN_BUDSEG" == "1" ]]; then
  STAGE_NAMES+=("PHASE 0")
fi
STAGE_NAMES+=("PHASE A" "PHASE B")
if should_run infer; then
  STAGE_NAMES+=("PHASE C")
fi
if should_run lomo; then
  STAGE_NAMES+=("PHASE D")
fi
TOTAL_STAGE_COUNT=${#STAGE_NAMES[@]}
COMPLETED_STAGE_COUNT=0

stage_start() {
  local stage_name="$1"
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
  echo "[Progress][Stage] START ${stage_name}"
}

stage_finish() {
  local stage_name="$1"
  COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
  local pct=$(( COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT ))
  local remaining=$(( TOTAL_STAGE_COUNT - COMPLETED_STAGE_COUNT ))
  echo "[Progress][Stage] DONE ${stage_name}"
  echo "[Progress][Overall] ${pct}% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, ${remaining} remaining)"
}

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
    echo "  ✓ Base config: $cfg"
  else
    echo "  (skip) missing: $cfg"
  fi
done

if [[ ${#BASE_CONFIG_FILES[@]} -lt 2 ]]; then
  echo "ERROR: Need at least 2 movie configs; found ${#BASE_CONFIG_FILES[@]}"
  exit 1
fi
if [[ ! -f "$TRACKPY_CONFIG" ]]; then
  echo "ERROR: TrackPy winner config not found: $TRACKPY_CONFIG"
  exit 1
fi
if [[ ! -f "$POSTFILTER_JSON" ]]; then
  echo "ERROR: Postfilter winner JSON not found: $POSTFILTER_JSON"
  exit 1
fi

echo ""
echo "Sweep winners:"
echo "  SWEEP_ROOT       = $SWEEP_ROOT"
echo "  TRACKPY_CONFIG   = $TRACKPY_CONFIG"
echo "  POSTFILTER_JSON  = $POSTFILTER_JSON"
echo "  PHASE            = $PHASE"
echo "  FORCE_RERUN_BUDSEG = $FORCE_RERUN_BUDSEG"
echo "  RUN_DIR          = $RUN_DIR"
echo ""

echo "Building winner overlay configs..."
BUILD_ARGS=(build-configs --trackpy-config "$TRACKPY_CONFIG" --out-dir "$WINNER_CONFIG_DIR")
for cfg in "${BASE_CONFIG_FILES[@]}"; do
  BUILD_ARGS+=(--movie-config "$cfg")
done
python -m pipeline.experiments.bud_detection_sweep.apply_winner "${BUILD_ARGS[@]}" > "$RUN_DIR/winner_config_list.txt"

CONFIG_FILES=()
while IFS= read -r line; do
  [[ -n "$line" ]] && CONFIG_FILES+=("$line")
done < "$RUN_DIR/winner_config_list.txt"

ACTIVE_CONFIG_LIST="$RUN_DIR/active_winner_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_CONFIG_LIST"
export ACTIVE_CONFIG_LIST

if [[ "$FORCE_RERUN_BUDSEG" == "1" ]]; then
  stage_start "PHASE 0"
  echo "================================================================================"
  echo "PHASE 0: INVALIDATE CACHED BUD/SEG + LINEAGE OUTPUTS"
  echo "================================================================================"
  INV_ARGS=(invalidate-budseg)
  for cfg in "${BASE_CONFIG_FILES[@]}"; do
    INV_ARGS+=(--movie-config "$cfg")
  done
  python -m pipeline.experiments.bud_detection_sweep.apply_winner "${INV_ARGS[@]}"
  echo ""
  stage_finish "PHASE 0"
fi

stage_start "PHASE A"
echo "================================================================================"
echo "PHASE A: STEPS 1–5 (BUD DETECTION + SEGMENTATION) WITH SWEEP WINNERS"
echo "================================================================================"
phase_a_total=${#CONFIG_FILES[@]}
phase_a_idx=0
for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
  phase_a_idx=$((phase_a_idx + 1))
  phase_a_remaining=$((phase_a_total - phase_a_idx))
  phase_a_pct=$((phase_a_idx * 100 / phase_a_total))
  echo "[Progress][Loop] ${phase_a_pct}% complete (${phase_a_idx}/${phase_a_total} configs, ${phase_a_remaining} remaining)"
  echo "Running steps 1–5: $CONFIG_FILE"
  python -m pipeline.main_budding_segmentation --config "$CONFIG_FILE"
done
stage_finish "PHASE A"

echo ""
stage_start "PHASE B"
echo "================================================================================"
echo "PHASE B: APPLY POSTFILTER TO EVAL DIRS"
echo "================================================================================"
PF_ARGS=(apply-postfilter --trackpy-config "$TRACKPY_CONFIG" --postfilter-json "$POSTFILTER_JSON")
for cfg in "${CONFIG_FILES[@]}"; do
  PF_ARGS+=(--movie-config "$cfg")
done
python -m pipeline.experiments.bud_detection_sweep.apply_winner "${PF_ARGS[@]}"
stage_finish "PHASE B"

if should_run infer; then
  stage_start "PHASE C"
  echo ""
  echo "================================================================================"
  echo "PHASE C: INFERENCE STEPS 6–8 (DEFAULT PRETRAINED BUNDLES FROM YAML)"
  echo "================================================================================"
  phase_c_total=${#CONFIG_FILES[@]}
  phase_c_idx=0
  for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
    phase_c_idx=$((phase_c_idx + 1))
    phase_c_remaining=$((phase_c_total - phase_c_idx))
    phase_c_pct=$((phase_c_idx * 100 / phase_c_total))
    echo "[Progress][Loop] ${phase_c_pct}% complete (${phase_c_idx}/${phase_c_total} configs, ${phase_c_remaining} remaining)"
    BASENAME=$(basename "$CONFIG_FILE")
    INFER_CFG="$RUN_DIR/inference_configs/${BASENAME%.yaml}.inference.yaml"
    mkdir -p "$RUN_DIR/inference_configs"
    python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$INFER_CFG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"Wrote {dst}")
PY
    EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
print((cfg.get("tarrow") or {})["experiment_dir"])
PY
)
    python -m pipeline.main_lineage_assignment --config "$INFER_CFG" --experiment-dir "$EXPERIMENT_DIR"
  done
  stage_finish "PHASE C"
fi

if should_run lomo; then
  stage_start "PHASE D"
  echo ""
  echo "================================================================================"
  echo "PHASE D: LOMO MANIFEST + CANDIDATES + TRAIN + STEP 6–8"
  echo "================================================================================"

  if [[ ! -f "$EXPERIMENTS_CONFIG" ]]; then
    echo "ERROR: experiments config not found: $EXPERIMENTS_CONFIG"
    exit 1
  fi

  OUTPUT_ROOT=$(python - <<PY
import json, os
from pathlib import Path
cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
out = Path(os.path.expanduser(os.path.expandvars(str(cfg.get("output_dir", "mother_assignment_sweep_winner_lomo")))))
scratch = Path(r"$SCRATCH_ROOT")
print(str(out if out.is_absolute() else scratch / out))
PY
)
  SEED=$(python - <<PY
import json
from pathlib import Path
print(int(json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text())["seed"]))
PY
)
  UNSUP_OUTPUT_DIR="$OUTPUT_ROOT/pairwise_logreg_lomo"
  SUP_OUTPUT_DIR="$OUTPUT_ROOT/logreg_classifier_lomo"
  CANDIDATES_CSV="$OUTPUT_ROOT/interpretable_candidates.csv"
  CANDIDATES_LABELLED_CSV="$OUTPUT_ROOT/interpretable_candidates_anchor_labelled.csv"

  echo "LOMO output root: $OUTPUT_ROOT"

  echo "Preflight: verifying Step 1-5 artifacts before manifest build..."
  python - <<PY
import json
import os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

config_list = Path(r"$ACTIVE_CONFIG_LIST").read_text(encoding="utf-8").splitlines()
config_files = [Path(line.strip()) for line in config_list if line.strip()]
missing_by_cfg = {}

for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    experiment_dir = os.path.expanduser(os.path.expandvars(str((cfg.get("tarrow") or {})["experiment_dir"])))
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"
    required = [
        eval_dir / "annotations" / "regions.csv",
        eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        eval_dir / "segmentation" / "regions.csv",
        eval_dir / "segmentation" / "cell_detection_masks.npz",
    ]
    for path in required:
        if not path.exists():
            missing_by_cfg.setdefault(str(cfg_path), []).append(str(path))

missing_cfgs_path = Path(r"$MISSING_CONFIGS_LIST")
if missing_by_cfg:
    print("Missing required artifacts before Phase D:")
    for cfg_path, paths in sorted(missing_by_cfg.items()):
        print(f"  - config: {cfg_path}")
        for path in paths:
            print(f"      * {path}")
    missing_cfgs_path.write_text(
        "\\n".join(sorted(missing_by_cfg.keys())) + "\\n",
        encoding="utf-8",
    )
    print("")
    print(
        "Will reconstruct missing artifacts by rerunning Steps 1-5 and postfilter "
        "for affected movie configs."
    )
else:
    missing_cfgs_path.write_text("", encoding="utf-8")
    print(f"Preflight OK: verified artifacts for {len(config_files)} movie configs.")
PY

  if [[ -s "$MISSING_CONFIGS_LIST" ]]; then
    echo "Repair: rebuilding missing artifacts for affected movies..."
    repair_total=$(wc -l < "$MISSING_CONFIGS_LIST")
    repair_idx=0
    while IFS= read -r REPAIR_CFG; do
      [[ -z "$REPAIR_CFG" ]] && continue
      repair_idx=$((repair_idx + 1))
      repair_remaining=$((repair_total - repair_idx))
      repair_pct=$((repair_idx * 100 / repair_total))
      echo "[Progress][Loop] ${repair_pct}% complete (${repair_idx}/${repair_total} configs, ${repair_remaining} remaining)"
      echo "Repairing via steps 1-5: $REPAIR_CFG"
      python -m pipeline.main_budding_segmentation --config "$REPAIR_CFG"
      echo "Repairing via postfilter: $REPAIR_CFG"
      python -m pipeline.experiments.bud_detection_sweep.apply_winner \
        apply-postfilter \
        --trackpy-config "$TRACKPY_CONFIG" \
        --postfilter-json "$POSTFILTER_JSON" \
        --movie-config "$REPAIR_CFG"
    done < "$MISSING_CONFIGS_LIST"

    echo "Post-repair preflight: verifying required artifacts now exist..."
    python - <<PY
import os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

config_list = Path(r"$ACTIVE_CONFIG_LIST").read_text(encoding="utf-8").splitlines()
config_files = [Path(line.strip()) for line in config_list if line.strip()]
missing = []

for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    experiment_dir = os.path.expanduser(os.path.expandvars(str((cfg.get("tarrow") or {})["experiment_dir"])))
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"
    required = [
        eval_dir / "annotations" / "regions.csv",
        eval_dir / "budding_regions" / "budding_regions_detection_masks.npz",
        eval_dir / "segmentation" / "regions.csv",
        eval_dir / "segmentation" / "cell_detection_masks.npz",
    ]
    for path in required:
        if not path.exists():
            missing.append(str(path))

if missing:
    print("ERROR: Artifacts still missing after repair:")
    for path in missing:
        print(f"  - {path}")
    raise SystemExit(1)

print(f"Post-repair preflight OK: verified artifacts for {len(config_files)} movie configs.")
PY
  fi

  python - <<PY
import json, os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config
from pipeline.lineages import build_lineage_event_skeleton, assign_daughters

config_list = Path(r"$ACTIVE_CONFIG_LIST").read_text(encoding="utf-8").splitlines()
config_files = [Path(line.strip()) for line in config_list if line.strip()]
experiments_config_path = Path(r"$EXPERIMENTS_CONFIG")
manifest_path = Path(r"$MANIFEST_PATH")
run_dir = Path(r"$RUN_DIR")

with experiments_config_path.open("r", encoding="utf-8") as f:
    exp_cfg = json.load(f)
candidate_defaults = exp_cfg.get("candidate_generation", {}) or {}
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"

movies_manifest = {}
parent_events_dir = run_dir / "parent_events_with_daughters"
parent_events_dir.mkdir(parents=True, exist_ok=True)

for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    movie_name = input_stem
    experiment_dir = os.path.expanduser(os.path.expandvars(str((cfg.get("tarrow") or {})["experiment_dir"])))
    eval_dir = Path(experiment_dir) / f"eval_{input_stem}"
    image_movie_tif = cfg.get("input_data_segmentation") or cfg.get("input_data")
    image_movie_tif = os.path.expanduser(os.path.expandvars(str(image_movie_tif)))

    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"
    for required in [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz]:
        if not required.exists():
            raise FileNotFoundError(f"Missing artifact: {required}")

    lineage_cfg = cfg.get("lineage", {}) or {}
    parent_df = build_lineage_event_skeleton(str(bud_regions_csv), lineage_col="lineage_id")
    daughter_df = assign_daughters(
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        parent_df=parent_df,
        output_csv=None,
        daughter_future_frames=int(lineage_cfg.get("daughter_future_frames", 8)),
        daughter_max_frame_offset=int(lineage_cfg.get("daughter_max_frame_offset", 10)),
        daughter_max_bbox_dist=float(lineage_cfg.get("daughter_max_bbox_dist", 45.0)),
        daughter_k_nearest=int(lineage_cfg.get("daughter_k_nearest", 16)),
        daughter_max_centroid_dist=float(lineage_cfg.get("daughter_max_centroid_dist", 80.0)),
        daughter_max_final_candidates=int(lineage_cfg.get("daughter_max_final_candidates", 10)),
        min_mean_overlap=float(lineage_cfg.get("min_mean_overlap", 0.05)),
        min_max_overlap=float(lineage_cfg.get("min_max_overlap", 0.10)),
        max_mean_boundary_dist=float(lineage_cfg.get("max_mean_boundary_dist", 25.0)),
        exclusive_daughter_assignment=bool(lineage_cfg.get("exclusive_daughter_assignment", True)),
    )
    parent_events_csv = parent_events_dir / f"{movie_name}_parent_events_with_daughters.csv"
    daughter_df.to_csv(parent_events_csv, index=False)

    entry = {
        "movie": movie_name,
        "input_stem": input_stem,
        "experiment_dir": str(experiment_dir),
        "eval_dir": str(eval_dir),
        "bud_regions_csv": str(bud_regions_csv),
        "bud_masks_npz": str(bud_masks_npz),
        "cell_regions_csv": str(cell_regions_csv),
        "cell_masks_npz": str(cell_masks_npz),
        "parent_events_csv": str(parent_events_csv),
        "image_movie_tif": str(image_movie_tif),
    }
    if not use_centroid:
        manual_csv = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
        if not manual_csv.exists():
            raise FileNotFoundError(
                f"Missing required ROI anchor CSV for {movie_name}: {manual_csv}"
            )
        entry["manual_csv"] = str(manual_csv)
    entry.update(candidate_defaults)
    movies_manifest[movie_name] = entry

manifest_path.write_text(json.dumps({"movies": movies_manifest}, indent=2), encoding="utf-8")
print(f"Wrote manifest: {manifest_path}")
PY

  python - <<PY
import json, os
from pathlib import Path
from pipeline.lineages.mother_assignment.features.interpretable_v2 import build_feature_tables_from_config

manifest = json.loads(Path(r"$MANIFEST_PATH").read_text(encoding="utf-8"))
exp_cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
movies = manifest.get("movies", {})
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    exp_cfg.setdefault("centroid_anchor_labelling", {})["shared_anchors_csv"] = shared_anchors

raw_movies = {}
for movie, entry in movies.items():
    raw_movies[movie] = {
        "eval_dir": entry.get("eval_dir"),
        "bud_regions_csv": entry["bud_regions_csv"],
        "bud_masks_npz": entry["bud_masks_npz"],
        "cell_regions_csv": entry["cell_regions_csv"],
        "cell_masks_npz": entry["cell_masks_npz"],
        "image_movie_tif": entry["image_movie_tif"],
    }
    if not use_centroid and entry.get("manual_csv"):
        raw_movies[movie]["manual_csv"] = entry["manual_csv"]
exp_cfg["raw_movies"] = raw_movies
exp_cfg["output_dir"] = r"$OUTPUT_ROOT"
features_cfg_path = Path(r"$FEATURES_CONFIG_JSON")
features_cfg_path.parent.mkdir(parents=True, exist_ok=True)
features_cfg_path.write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")
table = build_feature_tables_from_config(exp_cfg)
candidates_csv = Path(r"$CANDIDATES_CSV")
candidates_csv.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(candidates_csv, index=False)
print(f"Wrote {candidates_csv} ({len(table)} rows)")
PY

  if [[ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]]; then
    ANCHOR_ARGS=(
      --config "$FEATURES_CONFIG_JSON"
      --manifest "$MANIFEST_PATH"
      --candidates "$CANDIDATES_CSV"
      --out "$CANDIDATES_LABELLED_CSV"
    )
    if [[ -n "$CENTROID_ANCHORS_CSV" ]]; then
      ANCHOR_ARGS+=(--shared-anchors "$CENTROID_ANCHORS_CSV")
    fi
    python -m mother_assignment.features.apply_centroid_anchor_labels_batch "${ANCHOR_ARGS[@]}"
    CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
  fi

  # thesis_final_13: raw columns; pairwise trains with normalized policy.
  python -m mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model pairwise_logreg \
    --feature-set thesis_final_13 \
    --candidate-filter none \
    --out "$UNSUP_OUTPUT_DIR" \
    --seed "$SEED"

  python -m mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model logreg_classifier \
    --feature-set full_v2 \
    --candidate-filter none \
    --out "$SUP_OUTPUT_DIR" \
    --seed "$SEED"

  phase_d_total=$((2 * ${#CONFIG_FILES[@]}))
  phase_d_idx=0
  for MODEL_TYPE in pairwise_logreg logreg_classifier; do
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
      phase_d_idx=$((phase_d_idx + 1))
      phase_d_remaining=$((phase_d_total - phase_d_idx))
      phase_d_pct=$((phase_d_idx * 100 / phase_d_total))
      echo "[Progress][Loop] ${phase_d_pct}% complete (${phase_d_idx}/${phase_d_total} runs, ${phase_d_remaining} remaining)"
      BASENAME=$(basename "$CONFIG_FILE")
      TMP_CFG="$RUN_DIR/lomo_step8_configs/${MODEL_TYPE}_${BASENAME%.yaml}.yaml"
      mkdir -p "$RUN_DIR/lomo_step8_configs"
      python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config
src = Path(r"$CONFIG_FILE")
dst = Path(r"$TMP_CFG")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = cfg.get("lineage", {}) or {}
lineage["mother_model_type"] = r"$MODEL_TYPE"
lineage["pretrained_bundles_dir"] = r"$OUTPUT_ROOT"
lineage["model_bundle_path"] = None
cfg["lineage"] = lineage
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
      EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
print((cfg.get("tarrow") or {})["experiment_dir"])
PY
)
      python -m pipeline.main_lineage_assignment --config "$TMP_CFG" --experiment-dir "$EXPERIMENT_DIR"

      INPUT_STEM=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
inp = load_yaml_config(Path(r"$CONFIG_FILE"))["input_data"]
print(Path(str(inp)).stem.replace(".", "_"))
PY
)
      for _candidate in \
        "$EXPERIMENT_DIR/eval_${INPUT_STEM}/step8_validation" \
        "$EXPERIMENT_DIR/eval_${INPUT_STEM}/step8_mother_ranker_validation"; do
        if [[ -d "$_candidate" ]]; then
          DST="$RUN_DIR/lomo_step8_validations/$MODEL_TYPE/eval_${INPUT_STEM}"
          mkdir -p "$DST"
          cp -f "$_candidate"/* "$DST"/
          break
        fi
      done
    done
  done

  python - <<PY
import json
from pathlib import Path
import numpy as np
import pandas as pd

run_dir = Path(r"$RUN_DIR")
out_dir = run_dir / "lomo_step8_validations"
n_boot = int(r"$BOOTSTRAP_N")
seed = int(r"$SEED")
rng = np.random.default_rng(seed)

def bootstrap_ci(df):
    x = pd.to_numeric(df.get("is_correct"), errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    if n == 1:
        v = float(x[0])
        return v, v, v, 1
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), n

rows = []
for model_dir in sorted(out_dir.glob("*")):
    if not model_dir.is_dir():
        continue
    dfs = []
    for eval_dir in sorted(model_dir.glob("eval_*")):
        p = eval_dir / "validation_predictions_scored.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["eval_name"] = eval_dir.name
            dfs.append(df)
    if not dfs:
        continue
    all_df = pd.concat(dfs, ignore_index=True)
    all_df["manual_in_candidate_set"] = all_df.get("manual_in_candidate_set", False).fillna(False).astype(bool)
    all_df["n_mother_candidates"] = pd.to_numeric(all_df.get("n_mother_candidates"), errors="coerce")
    labeled = all_df.loc[pd.to_numeric(all_df.get("manual_mother_cell_id"), errors="coerce").notna()].copy()
    comparable = labeled.loc[labeled["manual_in_candidate_set"]].copy()
    for metric_name, sub in [
        ("all_labeled", labeled),
        ("comparable", comparable),
    ]:
        point, lo, hi, n_events = bootstrap_ci(sub)
        rows.append({
            "model_type": model_dir.name,
            "metric": metric_name,
            "n_events": int(n_events),
            "point_estimate_accuracy": point,
            "ci95_low": lo,
            "ci95_high": hi,
            "n_bootstrap": n_boot,
            "seed": seed,
        })

ci_df = pd.DataFrame(rows)
ci_csv = out_dir / "bootstrap_confidence_intervals.csv"
ci_df.to_csv(ci_csv, index=False)
print(f"Wrote {ci_csv}")
PY
  stage_finish "PHASE D"
fi

echo ""
echo "Finished: $(date)"
echo "Winner configs: $WINNER_CONFIG_DIR"
echo "Run artifacts:  $RUN_DIR"
if should_run lomo; then
  echo "LOMO bundles:   $OUTPUT_ROOT"
fi
echo "================================================================================"
