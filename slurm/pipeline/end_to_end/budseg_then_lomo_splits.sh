#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --mem=96gb
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=delta_budseg_lomo
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# SLURM job: phased pipeline run (bud/seg first, then LOMO split suite)
# ==============================================================================
#
# What this script does
# ---------------------
# Runs the pipeline in two phases for each **available** movie among mov1..mov6
# (a matching ``configs/pipeline_config_*_movN*.yaml`` must exist for that movie).
#
# - Phase A: run bud detection + segmentation outputs (pipeline "bud/seg" steps)
# - Phase B: build interpretable candidate features, train ranker bundles,
#            run Step 6-8 per movie, then bootstrap confidence intervals
#
# This is intended for "thesis experiment" style sweeps where you want fresh
# bud/seg artifacts before evaluating mother assignment.
#
# Inputs
# ------
# - Pipeline YAML configs (optional per movie): ``configs/pipeline_config_<DELTA>_mov{1..6}<SUFFIX>.yaml``
#   Only existing files are used; at least two are required for split validation.
# - Mother-assignment experiments config JSON:
#     pipeline/lineages/mother_assignment/experiments_config.json
#
# Usage
# -----
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh <DELTA_PATTERN> [MOV_SUFFIX] [BOOTSTRAP_N]
#
# Examples
# --------
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_1
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_4_8 _edges_found
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_1 "" 5000
#
# Outputs
# -------
# Writes all results under:
#   /scratch/$USER/runtime_data/yeast/
#
# including:
# - a per-run scratch RUN_DIR (manifests/config copies)
# - the resolved experiments output_dir (from experiments_config.json), forced onto scratch
# - step outputs from pipeline.main and the lineage validation suite
#
# Environment overrides
# ---------------------
#   USE_CENTROID_ANCHOR_LABELS=1
#   CENTROID_ANCHORS_CSV=/path/to/shared_anchor.csv
#   SKIP_PHASE1=1              # reuse existing step 1-5 outputs (verify artifacts)
#   SKIP_PHASE2=1              # reuse existing lomo_manifest.json in RUN_DIR
#   RESUME_RUN_DIR=/scratch/$USER/runtime_data/yeast/tmp/lomo_split_run_<JOBID>
#
# Resume from Phase 3 after a failed job (example):
#   SKIP_PHASE1=1 SKIP_PHASE2=1 RESUME_RUN_DIR=/scratch/$USER/.../lomo_split_run_29300571 \
#     sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_1
#
# Environment assumptions
# -----------------------
# - SLURM cluster with CUDA available
# - Module names match the cluster (Python/CUDA/GCCcore).
# - Virtualenv exists at: /scratch/$USER/venv/budding_detection/
# ==============================================================================

set -u
exec 2>&1

echo "================================================================================"
echo "PIPELINE PHASED RUN: BUD/SEG FIRST, THEN UNSUP+SUP EVAL + STEP8 + BOOTSTRAP CI"
echo "================================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"
echo ""

echo "Loading modules..."
module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0
echo ""

echo "Activating virtual environment..."
source /scratch/$USER/venv/budding_detection/bin/activate
which python
python --version
echo ""

WORK_DIR=$HOME/budding_detection
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

echo "Working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

# ------------------------------------------------------------------
# Usage
# -----
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_1
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_4_8 _edges_found
#   sbatch scripts/slurm_run_budseg_then_lomo_splits.sh delta_1 "" 5000
# ------------------------------------------------------------------

DELTA_PATTERN=${1:-delta_1}
MOV_SUFFIX=${2:-""}
BOOTSTRAP_N=${3:-2000}
USE_CENTROID_ANCHOR_LABELS=${USE_CENTROID_ANCHOR_LABELS:-1}
CENTROID_ANCHORS_CSV=${CENTROID_ANCHORS_CSV:-""}
SCRATCH_ROOT="/scratch/$USER/runtime_data/yeast"
EXPERIMENTS_CONFIG="$WORK_DIR/pipeline/lineages/mother_assignment/experiments_config.json"
SKIP_PHASE1=${SKIP_PHASE1:-0}
SKIP_PHASE2=${SKIP_PHASE2:-0}
RUN_DIR="$SCRATCH_ROOT/tmp/lomo_split_run_${SLURM_JOB_ID:-local_$$}"
if [ -n "${RESUME_RUN_DIR:-}" ]; then
    RUN_DIR="$RESUME_RUN_DIR"
fi
MANIFEST_PATH="$RUN_DIR/lomo_manifest.json"

echo "Using parameters:"
echo "  DELTA_PATTERN      = $DELTA_PATTERN"
echo "  MOV_SUFFIX         = $MOV_SUFFIX"
echo "  BOOTSTRAP_N        = $BOOTSTRAP_N"
echo "  USE_CENTROID_ANCHOR_LABELS = $USE_CENTROID_ANCHOR_LABELS"
echo "  CENTROID_ANCHORS_CSV       = ${CENTROID_ANCHORS_CSV:-<per-movie eval validation>}"
echo "  EXPERIMENTS_CONFIG = $EXPERIMENTS_CONFIG"
echo "  SKIP_PHASE1        = $SKIP_PHASE1"
echo "  SKIP_PHASE2        = $SKIP_PHASE2"
echo "  RESUME_RUN_DIR     = ${RESUME_RUN_DIR:-<new run>}"
echo "  RUN_DIR            = $RUN_DIR"
echo ""

mkdir -p "$RUN_DIR"

ALL_MOVIE_CONFIGS=(
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov2${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov3${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov4${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov5${MOV_SUFFIX}.yaml"
    "$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov6${MOV_SUFFIX}.yaml"
)

CONFIG_FILES=()
for CONFIG_FILE in "${ALL_MOVIE_CONFIGS[@]}"; do
    if [ -f "$CONFIG_FILE" ]; then
        CONFIG_FILES+=("$CONFIG_FILE")
        echo "  ✓ Pipeline config: $CONFIG_FILE"
    else
        echo "  (skip) missing pipeline config: $CONFIG_FILE"
    fi
done
echo ""

echo "Verifying required files..."
if [ ! -f "$EXPERIMENTS_CONFIG" ]; then
    echo "ERROR: experiments config not found: $EXPERIMENTS_CONFIG"
    exit 1
fi
if [ "${#CONFIG_FILES[@]}" -eq 0 ]; then
    echo "ERROR: No pipeline_config_* yaml files found for DELTA_PATTERN=$DELTA_PATTERN MOV_SUFFIX=$MOV_SUFFIX"
    exit 1
fi
if [ "${#CONFIG_FILES[@]}" -lt 2 ]; then
    echo "ERROR: At least 2 movies are required for LOMO split validation (found ${#CONFIG_FILES[@]} pipeline config(s))."
    exit 1
fi

ACTIVE_PIPELINE_CONFIG_LIST="$RUN_DIR/active_pipeline_configs.txt"
printf '%s\n' "${CONFIG_FILES[@]}" > "$ACTIVE_PIPELINE_CONFIG_LIST"
export ACTIVE_PIPELINE_CONFIG_LIST
echo "Active movies for this job: ${#CONFIG_FILES[@]} (list: $ACTIVE_PIPELINE_CONFIG_LIST)"
echo ""

OUTPUT_ROOT=$(python - <<PY
import json
import os
from pathlib import Path
p = Path(r"$EXPERIMENTS_CONFIG")
cfg = json.loads(p.read_text(encoding="utf-8"))
out = cfg.get("output_dir", "results/thesis_experiments")
scratch_root = Path(r"$SCRATCH_ROOT")
out_path = Path(os.path.expanduser(os.path.expandvars(str(out))))
if out_path.is_absolute():
    if str(out_path).startswith(str(scratch_root)):
        resolved = out_path
    else:
        resolved = scratch_root / out_path.name
else:
    resolved = scratch_root / out_path
print(str(resolved))
PY
)
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not resolve output_dir from $EXPERIMENTS_CONFIG"
    exit $EXIT_CODE
fi

SEED=$(python - <<PY
import json
from pathlib import Path
p = Path(r"$EXPERIMENTS_CONFIG")
cfg = json.loads(p.read_text(encoding="utf-8"))
print(int(cfg.get("seed", 7)))
PY
)
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not read seed from $EXPERIMENTS_CONFIG"
    exit $EXIT_CODE
fi

UNSUP_OUTPUT_DIR="$OUTPUT_ROOT/pairwise_logreg_lomo"
SUP_OUTPUT_DIR="$OUTPUT_ROOT/logreg_classifier_lomo"
CANDIDATES_CSV="$OUTPUT_ROOT/interpretable_candidates.csv"
CANDIDATES_LABELLED_CSV="$OUTPUT_ROOT/interpretable_candidates_anchor_labelled.csv"
FEATURES_CONFIG_JSON="$RUN_DIR/interpretable_features_config.json"

echo "Resolved run parameters:"
echo "  OUTPUT_ROOT      = $OUTPUT_ROOT"
echo "  CANDIDATES_CSV   = $CANDIDATES_CSV"
echo "  PAIRWISE_OUT     = $UNSUP_OUTPUT_DIR"
echo "  LOGREG_OUT       = $SUP_OUTPUT_DIR"
echo "  SEED             = $SEED"
echo ""

START_TIME=$(date +%s)
TOTAL_STAGE_COUNT=5
if [ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]; then
    TOTAL_STAGE_COUNT=$((TOTAL_STAGE_COUNT + 1))
fi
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

stage_start "PHASE 1"
if [ "$SKIP_PHASE1" = "1" ]; then
    echo "================================================================================"
    echo "PHASE 1: SKIPPED (SKIP_PHASE1=1) — verifying existing step 1-5 artifacts"
    echo "================================================================================"
    python - <<PY
import os
from pathlib import Path

from pipeline.config import load_yaml_config

config_list_path = Path(os.environ["ACTIVE_PIPELINE_CONFIG_LIST"])
config_files = [
    Path(line.strip())
    for line in config_list_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
missing = []
for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    if not input_data:
        raise ValueError(f"Missing input_data in {cfg_path}")
    input_stem = Path(str(input_data)).stem.replace(".", "_")
    experiment_dir_raw = ((cfg.get("tarrow", {}) or {}).get("experiment_dir"))
    if not experiment_dir_raw:
        raise ValueError(f"tarrow.experiment_dir is required in {cfg_path}")
    experiment_dir = Path(os.path.expanduser(os.path.expandvars(str(experiment_dir_raw))))
    eval_dir = experiment_dir / f"eval_{input_stem}"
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
    raise SystemExit("Missing step 1-5 artifacts:\n  " + "\n  ".join(missing))
print(f"Verified step 1-5 artifacts for {len(config_files)} movie config(s)")
PY
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "✗ FAILED: Step 1-5 artifact verification failed"
        exit $EXIT_CODE
    fi
else
    echo "================================================================================"
    echo "PHASE 1: RUN STEPS 1-5 FOR ALL MOVIES (BUD DETECTION + SEGMENTATION)"
    echo "================================================================================"
    phase1_total=${#CONFIG_FILES[@]}
    phase1_idx=0
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
        phase1_idx=$((phase1_idx + 1))
        phase1_remaining=$((phase1_total - phase1_idx))
        phase1_pct=$((phase1_idx * 100 / phase1_total))
        echo "[Progress][Loop] ${phase1_pct}% complete (${phase1_idx}/${phase1_total} configs, ${phase1_remaining} remaining)"
        echo "--------------------------------------------------------------------------------"
        echo "Running steps 1-5 for: $CONFIG_FILE"
        echo "Command: python -m pipeline.main_budding_segmentation --config $CONFIG_FILE"
        echo "--------------------------------------------------------------------------------"

        python -m pipeline.main_budding_segmentation --config "$CONFIG_FILE"
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "✗ FAILED: Steps 1-5 failed for $CONFIG_FILE (exit=$EXIT_CODE)"
            exit $EXIT_CODE
        fi
        echo "✓ Finished steps 1-5 for: $CONFIG_FILE"
        echo ""
    done
fi
stage_finish "PHASE 1"

stage_start "PHASE 2 PREP"
if [ "$SKIP_PHASE2" = "1" ]; then
    echo "================================================================================"
    echo "PHASE 2 PREP: SKIPPED (SKIP_PHASE2=1) — reusing manifest at $MANIFEST_PATH"
    echo "================================================================================"
    if [ ! -f "$MANIFEST_PATH" ]; then
        echo "✗ FAILED: Manifest not found: $MANIFEST_PATH"
        echo "  Set RESUME_RUN_DIR to the run directory from the job that completed Phase 2."
        exit 1
    fi
    python - <<PY
import json
from pathlib import Path

manifest_path = Path(r"$MANIFEST_PATH")
data = json.loads(manifest_path.read_text(encoding="utf-8"))
movies = data.get("movies", {})
if len(movies) < 2:
    raise SystemExit(f"Manifest must list at least 2 movies; found {len(movies)} in {manifest_path}")
print(f"Reusing manifest: {manifest_path}")
print("Movies:", ", ".join(sorted(movies.keys())))
PY
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "✗ FAILED: Manifest validation failed"
        exit $EXIT_CODE
    fi
else
    echo "================================================================================"
    echo "PHASE 2 PREP: BUILD LOMO MANIFEST FROM GENERATED STEP 1-5 OUTPUTS"
    echo "================================================================================"
    python - <<PY
import json
import os
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config
from pipeline.lineages import build_lineage_event_skeleton, assign_daughters

experiments_config_path = Path(r"$EXPERIMENTS_CONFIG")
manifest_path = Path(r"$MANIFEST_PATH")
run_dir = Path(r"$RUN_DIR")
config_list_path = Path(os.environ["ACTIVE_PIPELINE_CONFIG_LIST"])
config_files = [
    Path(line.strip())
    for line in config_list_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if len(config_files) < 2:
    raise SystemExit(f"Expected at least 2 config paths in {config_list_path}; got {len(config_files)}")

with experiments_config_path.open("r", encoding="utf-8") as f:
    exp_cfg = json.load(f)
candidate_defaults = exp_cfg.get("candidate_generation", {}) or {}
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    section = exp_cfg.setdefault("centroid_anchor_labelling", {})
    section["shared_anchors_csv"] = shared_anchors

movies_manifest = {}
parent_events_dir = run_dir / "parent_events_with_daughters"
parent_events_dir.mkdir(parents=True, exist_ok=True)
for cfg_path in config_files:
    cfg = load_yaml_config(cfg_path)
    input_data = cfg.get("input_data")
    if not input_data:
        raise ValueError(f"Missing input_data in {cfg_path}")

    input_stem = Path(str(input_data)).stem.replace(".", "_")
    movie_name = input_stem if input_stem.startswith("mov") else cfg_path.stem.split("_")[-1]
    experiment_dir_raw = ((cfg.get("tarrow", {}) or {}).get("experiment_dir"))
    experiment_dir = (
        os.path.expanduser(os.path.expandvars(str(experiment_dir_raw)))
        if experiment_dir_raw is not None
        else None
    )
    if not experiment_dir:
        raise ValueError(f"tarrow.experiment_dir is required in {cfg_path}")

    eval_dir = Path(str(experiment_dir)) / f"eval_{input_stem}"
    image_movie_tif = cfg.get("input_data_segmentation") or cfg.get("input_data")
    if image_movie_tif is not None:
        image_movie_tif = os.path.expanduser(os.path.expandvars(str(image_movie_tif)))

    bud_regions_csv = eval_dir / "annotations" / "regions.csv"
    bud_masks_npz = eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"
    cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
    cell_masks_npz = eval_dir / "segmentation" / "cell_detection_masks.npz"

    for required in [bud_regions_csv, bud_masks_npz, cell_regions_csv, cell_masks_npz]:
        if not required.exists():
            raise FileNotFoundError(f"Missing required step1-5 artifact for manifest prep: {required}")

    lineage_cfg = cfg.get("lineage", {}) or {}
    parent_df = build_lineage_event_skeleton(str(bud_regions_csv), lineage_col="lineage_id")
    daughter_df = assign_daughters(
        bud_regions_csv=str(bud_regions_csv),
        bud_masks_npz=str(bud_masks_npz),
        cell_regions_csv=str(cell_regions_csv),
        cell_masks_npz=str(cell_masks_npz),
        parent_df=parent_df,
        output_csv=None,
        daughter_future_frames=int(lineage_cfg.get("daughter_future_frames", 5)),
        daughter_max_frame_offset=int(lineage_cfg.get("daughter_max_frame_offset", 6)),
        daughter_max_bbox_dist=float(lineage_cfg.get("daughter_max_bbox_dist", 30.0)),
        daughter_k_nearest=int(lineage_cfg.get("daughter_k_nearest", 12)),
        daughter_max_centroid_dist=float(lineage_cfg.get("daughter_max_centroid_dist", 50.0)),
        daughter_max_final_candidates=int(lineage_cfg.get("daughter_max_final_candidates", 6)),
        min_mean_overlap=float(lineage_cfg.get("min_mean_overlap", 0.15)),
        min_max_overlap=float(lineage_cfg.get("min_max_overlap", 0.30)),
        max_mean_boundary_dist=float(lineage_cfg.get("max_mean_boundary_dist", 15.0)),
        exclusive_daughter_assignment=bool(lineage_cfg.get("exclusive_daughter_assignment", True)),
    )

    parent_events_csv = parent_events_dir / f"{movie_name}_parent_events_with_daughters.csv"
    daughter_df.to_csv(parent_events_csv, index=False)
    if "daughter_cell_id" not in daughter_df.columns:
        raise ValueError(
            f"Daughter-assigned parent table for {movie_name} misses daughter_cell_id: {parent_events_csv}"
        )

    movie_entry = {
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
        movie_entry["manual_csv"] = str(manual_csv)
    movie_entry.update(candidate_defaults)
    movies_manifest[movie_name] = movie_entry

manifest_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.write_text(json.dumps({"movies": movies_manifest}, indent=2, sort_keys=True), encoding="utf-8")
print(f"Wrote manifest: {manifest_path}")
print("Movies:", ", ".join(sorted(movies_manifest.keys())))
PY
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "✗ FAILED: Could not generate LOMO manifest"
        exit $EXIT_CODE
    fi
fi
stage_finish "PHASE 2 PREP"

stage_start "PHASE 3"
echo "================================================================================"
echo "PHASE 3: BUILD INTERPRETABLE CANDIDATE FEATURE TABLE"
echo "================================================================================"
python - <<PY
import json
import os
from pathlib import Path

from pipeline.lineages.mother_assignment.features.interpretable_v2 import build_feature_tables_from_config

manifest = json.loads(Path(r"$MANIFEST_PATH").read_text(encoding="utf-8"))
exp_cfg = json.loads(Path(r"$EXPERIMENTS_CONFIG").read_text(encoding="utf-8"))
movies = manifest.get("movies", {})
use_centroid = os.environ.get("USE_CENTROID_ANCHOR_LABELS", "1") != "0"
shared_anchors = os.environ.get("CENTROID_ANCHORS_CSV", "").strip() or None
if shared_anchors:
    section = exp_cfg.setdefault("centroid_anchor_labelling", {})
    section["shared_anchors_csv"] = shared_anchors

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
features_cfg_path = Path(r"$FEATURES_CONFIG_JSON")
features_cfg_path.parent.mkdir(parents=True, exist_ok=True)
features_cfg_path.write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")

table = build_feature_tables_from_config(exp_cfg)
candidates_csv = Path(r"$CANDIDATES_CSV")
candidates_csv.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(candidates_csv, index=False)
print(f"Wrote features config: {features_cfg_path}")
print(f"Wrote candidate features: {candidates_csv} ({len(table)} rows)")
PY
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Could not build interpretable candidate feature table"
    exit $EXIT_CODE
fi
stage_finish "PHASE 3"

if [ "$USE_CENTROID_ANCHOR_LABELS" != "0" ]; then
    stage_start "PHASE 3b"
    echo "================================================================================"
    echo "PHASE 3b: APPLY CENTROID ANCHOR LABELS TO CANDIDATE TABLE"
    echo "================================================================================"
    ANCHOR_LABEL_ARGS=(
        --config "$FEATURES_CONFIG_JSON"
        --manifest "$MANIFEST_PATH"
        --candidates "$CANDIDATES_CSV"
        --out "$CANDIDATES_LABELLED_CSV"
    )
    if [ -n "$CENTROID_ANCHORS_CSV" ]; then
        ANCHOR_LABEL_ARGS+=(--shared-anchors "$CENTROID_ANCHORS_CSV")
    fi
    python -m mother_assignment.features.apply_centroid_anchor_labels_batch "${ANCHOR_LABEL_ARGS[@]}"
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "✗ FAILED: Centroid anchor labelling failed (exit=$EXIT_CODE)"
        exit $EXIT_CODE
    fi
    CANDIDATES_CSV="$CANDIDATES_LABELLED_CSV"
    stage_finish "PHASE 3b"
else
    echo "[Progress][Stage] SKIP PHASE 3b (centroid anchor labelling disabled)"
fi

stage_start "PHASE 4"
echo "================================================================================"
echo "PHASE 4: TRAIN INTERPRETABLE RANKER BUNDLES (LOMO)"
echo "================================================================================"
# thesis_final_13: raw columns in candidates CSV; pairwise_logreg trains with
# train-fold-normalized thesis_final_13_normalized policy (see mother_assignment.models.train).
python -m mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model pairwise_logreg \
    --feature-set thesis_final_13 \
    --candidate-filter none \
    --out "$UNSUP_OUTPUT_DIR" \
    --seed "$SEED"
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: pairwise_logreg LOMO training failed (exit=$EXIT_CODE)"
    exit $EXIT_CODE
fi

python -m mother_assignment.models.train \
    --candidates "$CANDIDATES_CSV" \
    --model logreg_classifier \
    --feature-set full_v2 \
    --candidate-filter none \
    --out "$SUP_OUTPUT_DIR" \
    --seed "$SEED"
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: logreg_classifier LOMO training failed (exit=$EXIT_CODE)"
    exit $EXIT_CODE
fi
stage_finish "PHASE 4"

stage_start "PHASE 5"
echo "================================================================================"
echo "PHASE 5: RUN STEP 6-8 VALIDATION FOR BOTH MODELS (PER MOVIE)"
echo "================================================================================"
UNSUP_BUNDLE="$UNSUP_OUTPUT_DIR/model_bundle.joblib"
SUP_BUNDLE="$SUP_OUTPUT_DIR/model_bundle.joblib"

if [ ! -f "$UNSUP_BUNDLE" ]; then
    echo "✗ FAILED: Missing pairwise_logreg bundle: $UNSUP_BUNDLE"
    exit 1
fi
if [ ! -f "$SUP_BUNDLE" ]; then
    echo "✗ FAILED: Missing logreg_classifier bundle: $SUP_BUNDLE"
    exit 1
fi

phase5_total=$((2 * ${#CONFIG_FILES[@]}))
phase5_idx=0
for MODEL_TYPE in pairwise_logreg logreg_classifier; do
    if [ "$MODEL_TYPE" = "pairwise_logreg" ]; then
        MODEL_BUNDLE="$UNSUP_BUNDLE"
    else
        MODEL_BUNDLE="$SUP_BUNDLE"
    fi

    echo "--------------------------------------------------------------------------------"
    echo "MODEL_TYPE=$MODEL_TYPE"
    echo "MODEL_BUNDLE=$MODEL_BUNDLE"
    echo "--------------------------------------------------------------------------------"
    for CONFIG_FILE in "${CONFIG_FILES[@]}"; do
        phase5_idx=$((phase5_idx + 1))
        phase5_remaining=$((phase5_total - phase5_idx))
        phase5_pct=$((phase5_idx * 100 / phase5_total))
        echo "[Progress][Loop] ${phase5_pct}% complete (${phase5_idx}/${phase5_total} runs, ${phase5_remaining} remaining)"
        BASENAME=$(basename "$CONFIG_FILE")
        TMP_CFG="$RUN_DIR/step8_configs/${MODEL_TYPE}_${BASENAME%.yaml}.yaml"

        python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$TMP_CFG")
cfg = load_yaml_config(src)
src_input_data = cfg.get("input_data")
src_input_data_seg = cfg.get("input_data_segmentation")
src_lineage = cfg.get("lineage", {}) or {}
src_mother_image_movie = src_lineage.get("mother_image_movie")
cfg["mode"] = "inference"
lineage = cfg.get("lineage", {}) or {}
lineage["mother_model_type"] = r"$MODEL_TYPE"
lineage["pretrained_bundles_dir"] = r"$OUTPUT_ROOT"
lineage["model_bundle_path"] = None
cfg["lineage"] = lineage
cfg.setdefault("step8", {})
cfg["step8"].setdefault("manual_scores_csv", None)
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

written = yaml.safe_load(dst.read_text(encoding="utf-8")) or {}
written_lineage = written.get("lineage", {}) or {}
if written.get("input_data") != src_input_data:
    raise ValueError(
        f"input_data changed unexpectedly for {src.name}: "
        f"src={src_input_data!r}, dst={written.get('input_data')!r}"
    )
if written.get("input_data_segmentation") != src_input_data_seg:
    raise ValueError(
        f"input_data_segmentation changed unexpectedly for {src.name}: "
        f"src={src_input_data_seg!r}, dst={written.get('input_data_segmentation')!r}"
    )
if written_lineage.get("mother_image_movie") != src_mother_image_movie:
    raise ValueError(
        f"lineage.mother_image_movie changed unexpectedly for {src.name}: "
        f"src={src_mother_image_movie!r}, dst={written_lineage.get('mother_image_movie')!r}"
    )
print(f"Wrote config: {dst}")
PY
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "✗ FAILED: Could not build model-specific config for $CONFIG_FILE"
            exit $EXIT_CODE
        fi

        EXPERIMENT_DIR=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
exp = ((cfg.get("tarrow", {}) or {}).get("experiment_dir"))
if not exp:
    raise ValueError("tarrow.experiment_dir missing in config")
print(exp)
PY
)
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "✗ FAILED: Could not resolve experiment dir from $CONFIG_FILE"
            exit $EXIT_CODE
        fi

        INPUT_STEM=$(python - <<PY
from pathlib import Path
from pipeline.config import load_yaml_config
cfg = load_yaml_config(Path(r"$CONFIG_FILE"))
inp = cfg.get("input_data")
if not inp:
    raise ValueError("input_data missing in config")
print(Path(str(inp)).stem.replace(".", "_"))
PY
)
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "✗ FAILED: Could not resolve input stem from $CONFIG_FILE"
            exit $EXIT_CODE
        fi

        python -m pipeline.main_lineage_assignment --config "$TMP_CFG" --experiment-dir "$EXPERIMENT_DIR"
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "✗ FAILED: lineage+step8 run failed for $CONFIG_FILE (model=$MODEL_TYPE)"
            exit $EXIT_CODE
        fi

        SRC_STEP8_DIR=""
        for _candidate in \
            "$EXPERIMENT_DIR/eval_${INPUT_STEM}/step8_validation" \
            "$EXPERIMENT_DIR/eval_${INPUT_STEM}/step8_mother_ranker_validation"; do
            if [ -d "$_candidate" ]; then
                SRC_STEP8_DIR="$_candidate"
                break
            fi
        done
        DST_STEP8_DIR="$RUN_DIR/step8_validations/$MODEL_TYPE/eval_${INPUT_STEM}"
        mkdir -p "$DST_STEP8_DIR"
        if [ ! -d "$SRC_STEP8_DIR" ]; then
            echo "✗ FAILED: Expected Step 8 output dir not found: $SRC_STEP8_DIR"
            exit 1
        fi
        cp -f "$SRC_STEP8_DIR"/* "$DST_STEP8_DIR"/
        echo "Copied Step 8 outputs to: $DST_STEP8_DIR"
    done
done
stage_finish "PHASE 5"

stage_start "PHASE 6"
echo "================================================================================"
echo "PHASE 6: BOOTSTRAP CONFIDENCE INTERVALS FOR STEP 8 METRICS"
echo "================================================================================"
python - <<PY
import json
from pathlib import Path
import numpy as np
import pandas as pd

run_dir = Path(r"$RUN_DIR")
out_dir = run_dir / "step8_validations"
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
    point = float(x.mean())
    lo = float(np.quantile(samples, 0.025))
    hi = float(np.quantile(samples, 0.975))
    return point, lo, hi, n

rows = []
for model_dir in sorted(out_dir.glob("*")):
    if not model_dir.is_dir():
        continue
    model_type = model_dir.name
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

    subsets = [
        ("all_labeled", labeled),
        ("comparable", comparable),
        ("single_all_labeled", labeled.loc[labeled["n_mother_candidates"] == 1].copy()),
        ("multi_all_labeled", labeled.loc[labeled["n_mother_candidates"] > 1].copy()),
        ("single_comparable", comparable.loc[comparable["n_mother_candidates"] == 1].copy()),
        ("multi_comparable", comparable.loc[comparable["n_mother_candidates"] > 1].copy()),
    ]

    for metric_name, sub in subsets:
        point, lo, hi, n_events = bootstrap_ci(sub)
        rows.append(
            {
                "model_type": model_type,
                "metric": metric_name,
                "n_events": int(n_events),
                "point_estimate_accuracy": point,
                "ci95_low": lo,
                "ci95_high": hi,
                "n_bootstrap": int(n_boot),
                "seed": int(seed),
            }
        )

ci_df = pd.DataFrame(rows)
ci_csv = out_dir / "bootstrap_confidence_intervals.csv"
ci_json = out_dir / "bootstrap_confidence_intervals.json"
ci_df.to_csv(ci_csv, index=False)
ci_json.write_text(
    json.dumps(
        {
            "n_bootstrap": int(n_boot),
            "seed": int(seed),
            "rows": ci_df.to_dict(orient="records"),
            "csv": str(ci_csv),
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"Wrote bootstrap CI CSV: {ci_csv}")
print(f"Wrote bootstrap CI JSON: {ci_json}")
PY
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "✗ FAILED: Bootstrap CI computation failed"
    exit $EXIT_CODE
fi
stage_finish "PHASE 6"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo "✓ SUCCESS: Phased run completed."
echo "  1) Steps 1-5 for each included movie (${#CONFIG_FILES[@]} config(s))"
echo "  2) Unsupervised LOMO split training + validation"
echo "  3) Supervised LOMO training + evaluation"
echo "  4) Step 8 validation for unsupervised + supervised"
echo "  5) Bootstrap confidence intervals for Step 8 metrics"
echo "Elapsed time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "Outputs:"
echo "  Unsupervised: $UNSUP_OUTPUT_DIR"
echo "  Supervised:   $SUP_OUTPUT_DIR"
echo "  Step8 + CI:   $RUN_DIR/step8_validations"
echo "Log file:"
echo "  /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
echo "================================================================================"

exit 0
