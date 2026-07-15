#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=mov1_s6s8
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# SLURM job: run only pipeline steps 6-8 for mov1
# ==============================================================================
#
# Usage:
#   sbatch scripts/slurm_run_steps6_8_mov1.sh delta_1
#   sbatch scripts/slurm_run_steps6_8_mov1.sh delta_4_8 _edges_found
#   sbatch scripts/slurm_run_steps6_8_mov1.sh configs/pipeline_config_delta_1_mov1.yaml
#
# Optional env controls:
#   TRAIN_LOCAL_MODEL=1            # default: 1, train mov1 subset model before Step 6
#   TRAIN_SUBSET_PERCENT=100       # percentage of eligible labeled+present events to use
#   TRAIN_SUBSET_EVENTS=0          # optional hard cap on selected events (0 = no cap)
#   TRAIN_MODEL=pairwise_logreg    # pairwise_logreg|logreg_classifier|linear_svm
#   TRAIN_FEATURE_SET=thesis_final_13_normalized   # trained models (default)
#   TRAIN_CANDIDATE_FILTER=fair_adult_disk_pm1
#   TRAIN_OUT_DIR=/scratch/$USER/runtime_data/yeast/experiments/local_mov1_train
#
# Notes:
# - This launcher calls `python -m pipeline.main_lineage_assignment`.
# - Steps 1-5 outputs must already exist in the eval directory.
# - If `tarrow.experiment_dir` is missing in the YAML, set EXPERIMENT_DIR env var.
# ==============================================================================

set -euo pipefail
exec 2>&1

echo "================================================================================"
echo "YEAST PIPELINE - MOV1 LINEAGE ONLY (STEPS 6-8)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Job Name: ${SLURM_JOB_NAME:-mov1_s6s8}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Started: $(date)"
echo

echo "Loading modules..."
module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
module load CUDA/12.6.0
echo

echo "Activating virtual environment..."
source /scratch/$USER/venv/budding_detection/bin/activate
which python
python --version
echo

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$HOME/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"
echo "Working directory: $(pwd)"
echo

ARG1="${1:-delta_1}"
ARG2="${2:-}"

if [[ "$ARG1" == *.yaml ]]; then
  CONFIG_FILE="$ARG1"
else
  DELTA_PATTERN="$ARG1"
  MOV_SUFFIX="$ARG2"
  CONFIG_FILE="$WORK_DIR/configs/pipeline_config_${DELTA_PATTERN}_mov1${MOV_SUFFIX}.yaml"
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "ERROR: Config file not found: $CONFIG_FILE"
  exit 1
fi

echo "Using config: $CONFIG_FILE"
if [[ -n "${EXPERIMENT_DIR:-}" ]]; then
  echo "Using EXPERIMENT_DIR override: $EXPERIMENT_DIR"
fi
echo

TRAIN_LOCAL_MODEL="${TRAIN_LOCAL_MODEL:-1}"
TRAIN_SUBSET_PERCENT="${TRAIN_SUBSET_PERCENT:-100}"
TRAIN_SUBSET_EVENTS="${TRAIN_SUBSET_EVENTS:-0}"
TRAIN_MODEL="${TRAIN_MODEL:-pairwise_logreg}"
TRAIN_FEATURE_SET="${TRAIN_FEATURE_SET:-thesis_final_13_normalized}"
TRAIN_CANDIDATE_FILTER="${TRAIN_CANDIDATE_FILTER:-fair_adult_disk_pm1}"

if [[ "$TRAIN_LOCAL_MODEL" == "1" ]]; then
  TOTAL_STAGE_COUNT=2
else
  TOTAL_STAGE_COUNT=1
fi
COMPLETED_STAGE_COUNT=0
echo "[Progress][Overall] 0% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, $((TOTAL_STAGE_COUNT-COMPLETED_STAGE_COUNT)) remaining)"

START_TIME=$(date +%s)

TMP_DIR="${WORK_DIR}/.tmp/slurm_mov1_s6s8_${SLURM_JOB_ID:-local_$$}"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT
RUN_CONFIG_FILE="$CONFIG_FILE"

if [[ "$TRAIN_LOCAL_MODEL" == "1" ]]; then
  echo "[Progress][Stage] START Train local mov1 subset model"
  python - <<PY
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

from pipeline.config import load_pipeline_config
from pipeline.lineages.mother_assignment.features import interpretable_v2 as iv2
from pipeline.lineages.mother_assignment.features.label_candidates_from_centroid_anchors import (
    label_candidates_from_centroid_anchors,
)

config_path = Path(r"$CONFIG_FILE")
cfg = load_pipeline_config(config_path)

if r"${EXPERIMENT_DIR:-}":
    exp_dir = Path(r"${EXPERIMENT_DIR:-}")
else:
    if not cfg.tarrow.experiment_dir:
        raise ValueError(
            "No tarrow.experiment_dir in config and no EXPERIMENT_DIR override provided."
        )
    exp_dir = Path(cfg.tarrow.experiment_dir).expanduser()

input_name = Path(cfg.input_data).stem.replace(".", "_")
eval_dir = exp_dir / f"eval_{input_name}"

def _expand(p):
    if p is None:
        return None
    return str(Path(os.path.expandvars(os.path.expanduser(str(p)))))

image_movie = _expand(cfg.input_data_segmentation or cfg.input_data)
manual_anchor = eval_dir / "validation" / "bud_mother_rois_propagated_long.csv"
if not manual_anchor.exists():
    raise FileNotFoundError(
        f"Missing required ROI anchor CSV: {manual_anchor}"
    )
manual_csv = _expand(manual_anchor)

movie_cfg = {
    "bud_regions_csv": _expand(eval_dir / "annotations" / "regions.csv"),
    "bud_masks_npz": _expand(eval_dir / "budding_regions" / "budding_regions_detection_masks.npz"),
    "cell_regions_csv": _expand(eval_dir / "segmentation" / "regions.csv"),
    "cell_masks_npz": _expand(eval_dir / "segmentation" / "cell_detection_masks.npz"),
    "image_movie_tif": image_movie,
}

for key, p in movie_cfg.items():
    if key.endswith("_csv") or key.endswith("_npz") or key.endswith("_tif"):
        if p and not Path(p).exists():
            raise FileNotFoundError(f"Missing required file for training prep: {key}={p}")

exp_cfg = {
    "seed": cfg.seed,
    "manual_event_col": "event_id",
    "manual_mother_col": "manual_mother_cell_id",
    "manual_duplicate_keep": "last",
    "image_channel_index": 0,
    "raw_movies": {input_name: movie_cfg},
    "candidate_generation": {
        "max_candidates": int(cfg.lineage.max_final_candidates),
        "min_age_frames": int(cfg.lineage.min_mother_cell_age_frames),
        "mother_birth_frames": int(cfg.lineage.mother_birth_frames),
        "mother_candidate_band_dilation_iters": int(cfg.lineage.mother_candidate_band_dilation_iters),
        "mother_candidate_band_scale_from_bud_equivalent_radius": bool(
            cfg.lineage.mother_candidate_band_scale_from_bud_equivalent_radius
        ),
        "mother_candidate_band_dilation_cap_iters": int(
            cfg.lineage.mother_candidate_band_dilation_cap_iters
        ),
        "bud_motion_future_frames": int(cfg.lineage.bud_motion_future_frames),
    },
    "feature_build": {
        "drop_missing_manual_candidates": False,
        "verbose_candidate_recall": True,
    },
    "interpretable_features": {"force_include_manual_mother": False},
}

table_unlabelled = iv2.build_feature_tables_from_config(exp_cfg, movies=[input_name])
if table_unlabelled.empty:
    raise RuntimeError("Built empty candidate table for mov1.")

tmp_dir = Path(r"$TMP_DIR")
unlabelled_csv = tmp_dir / "mov1_subset_candidates_unlabelled.csv"
labelled_csv = tmp_dir / "mov1_subset_candidates_labelled.csv"
table_unlabelled.to_csv(unlabelled_csv, index=False)

label_summary = label_candidates_from_centroid_anchors(
    anchors_csv=manual_csv,
    candidates_csv=unlabelled_csv,
    bud_regions_csv=movie_cfg["bud_regions_csv"],
    bud_masks_npz=movie_cfg["bud_masks_npz"],
    cell_regions_csv=movie_cfg["cell_regions_csv"],
    cell_masks_npz=movie_cfg["cell_masks_npz"],
    out_csv=labelled_csv,
    movie=input_name,
    bud_match_radius_px=15.0,
    mother_match_radius_px=25.0,
    temporal_tolerance_frames=3,
    segmentation_frame_offset=0,
    drop_unmatched_anchors=False,
    require_mother_within_radius=True,
)
table = pd.read_csv(labelled_csv)
if table.empty:
    raise RuntimeError("Built empty candidate table for mov1.")

if "manual_in_initial_candidates" not in table.columns:
    table["manual_in_initial_candidates"] = 0
    for event_id, group in table.groupby("event_id"):
        manual_ids = (
            pd.to_numeric(group.get("manual_mother_cell_id"), errors="coerce")
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if not manual_ids:
            continue
        candidate_ids = (
            pd.to_numeric(group.get("candidate_cell_id"), errors="coerce")
            .dropna()
            .astype(int)
            .tolist()
        )
        manual_in_candidates = any(mid in candidate_ids for mid in manual_ids)
        table.loc[table["event_id"] == event_id, "manual_in_initial_candidates"] = int(
            manual_in_candidates
        )

labelled = table.loc[table["event_has_manual"] == 1].copy()
if labelled.empty:
    raise RuntimeError("No labeled rows found in mov1 candidate table.")

# Eligible events: manual labels exist AND manual mother was already present in
# the initial candidate set (not force-included post hoc).
if "manual_in_initial_candidates" not in labelled.columns:
    raise RuntimeError(
        "Expected column manual_in_initial_candidates in candidate table; cannot enforce present-set filtering."
    )

labeled_events_total = (
    labelled.groupby("event_id", as_index=False)
    .size()
    .rename(columns={"size": "n_rows"})
)
eligible = labelled.loc[labelled["manual_in_initial_candidates"].astype(int) == 1].copy()
eligible_events = (
    eligible.groupby("event_id", as_index=False)
    .agg(t_birth=("t_birth", "min"))
    .sort_values("t_birth")
)
eligible_mode = "initial_present_only"
if eligible_events.empty:
    # ROI-anchor projection can label events even when the historical
    # manual_in_initial_candidates flag is absent/zeroed after relabelling.
    # Fall back to all labelled events so local smoke-test training can proceed.
    eligible_events = (
        labelled.groupby("event_id", as_index=False)
        .agg(t_birth=("t_birth", "min"))
        .sort_values("t_birth")
    )
    eligible_mode = "all_labelled_fallback"
    if eligible_events.empty:
        raise RuntimeError("No eligible labelled events found after ROI anchor relabelling.")

subset_percent = float(r"$TRAIN_SUBSET_PERCENT")
if subset_percent <= 0 or subset_percent > 100:
    raise ValueError(f"TRAIN_SUBSET_PERCENT must be in (0,100], got {subset_percent}")

n_eligible = int(len(eligible_events))
n_by_percent = max(1, int(np.ceil(n_eligible * (subset_percent / 100.0))))
subset_cap = int(r"$TRAIN_SUBSET_EVENTS")
if subset_cap > 0:
    n_select = min(n_by_percent, subset_cap)
else:
    n_select = n_by_percent

events = eligible_events.head(n_select)["event_id"].astype(int).tolist()
subset = table[table["event_id"].isin(events)].copy()
if subset.empty:
    raise RuntimeError("Subset candidate table became empty after event filtering.")

candidates_csv = tmp_dir / "mov1_subset_candidates.csv"
subset.to_csv(candidates_csv, index=False)

meta = {
    "input_name": input_name,
    "eval_dir": str(eval_dir),
    "manual_csv": str(manual_csv),
    "n_rows_all": int(len(table)),
    "n_rows_subset": int(len(subset)),
    "n_events_labeled_total": int(len(labeled_events_total)),
    "n_events_labeled_present_total": int(n_eligible),
    "n_events_labeled_initial_present_total": int(
        labelled.loc[labelled["manual_in_initial_candidates"].astype(int) == 1, "event_id"]
        .nunique()
    ),
    "eligible_mode": eligible_mode,
    "n_labelled_rows_subset": int((subset["event_has_manual"] == 1).sum()),
    "n_events_subset": int(len(events)),
    "subset_percent_of_labeled_present": subset_percent,
    "n_events_selected_by_percent": int(n_by_percent),
    "subset_event_cap": int(subset_cap),
    "events_subset": [int(e) for e in events],
    "anchor_label_summary": label_summary,
}
(tmp_dir / "mov1_subset_training_manifest.json").write_text(
    json.dumps(meta, indent=2),
    encoding="utf-8",
)
print(f"Prepared subset candidates: {candidates_csv}")
print(json.dumps(meta, indent=2))
PY

  if [[ -n "${TRAIN_OUT_DIR:-}" ]]; then
    TRAIN_OUTPUT_DIR="$TRAIN_OUT_DIR"
  else
    TRAIN_OUTPUT_DIR="/scratch/$USER/runtime_data/yeast/experiments/local_mov1_train/${SLURM_JOB_ID:-local}"
  fi
  mkdir -p "$TRAIN_OUTPUT_DIR"

  python - <<PY
from pathlib import Path
import json
import joblib
import pandas as pd

from mother_assignment.models.data import (
    load_candidate_table,
    apply_candidate_filter,
    validate_candidate_table,
)
from mother_assignment.models.candidate_geometry_filter import (
    geometry_filter_kwargs_from_paths,
    requires_geometry_filter,
)
from mother_assignment.models.feature_sets import get_feature_set
from pipeline.config import load_pipeline_config
from pipeline.experiments.crop_detail_threshold.train_standard_model_bundles import train_model

config_path = Path(r"$CONFIG_FILE")
cfg = load_pipeline_config(config_path)
if r"${EXPERIMENT_DIR:-}":
    exp_dir = Path(r"${EXPERIMENT_DIR:-}")
else:
    exp_dir = Path(cfg.tarrow.experiment_dir).expanduser()
input_name = Path(cfg.input_data).stem.replace(".", "_")
eval_dir = exp_dir / f"eval_{input_name}"
cell_regions_csv = eval_dir / "segmentation" / "regions.csv"
bud_regions_csv = eval_dir / "annotations" / "regions.csv"

candidates_csv = Path(r"$TMP_DIR/mov1_subset_candidates.csv")
out_dir = Path(r"$TRAIN_OUTPUT_DIR")
out_dir.mkdir(parents=True, exist_ok=True)

model_name = str(r"$TRAIN_MODEL")
feature_set = str(r"$TRAIN_FEATURE_SET")
candidate_filter = str(r"$TRAIN_CANDIDATE_FILTER")
seed = 7
max_iter = 100000
class_weight = "balanced"
C = 0.1

table = load_candidate_table(candidates_csv)
geo_kwargs = {}
if requires_geometry_filter(candidate_filter):
    geo_kwargs = geometry_filter_kwargs_from_paths(
        table,
        cell_regions_csv=cell_regions_csv,
        bud_regions_csv=bud_regions_csv,
    )
filtered = apply_candidate_filter(table, candidate_filter, **geo_kwargs)
validate_candidate_table(filtered, table.columns)

labelled = filtered[filtered["event_has_manual"] == 1].copy()
if labelled.empty:
    raise RuntimeError("No labelled rows after filter.")
if labelled["is_manual_mother"].nunique() < 2:
    raise RuntimeError("Need both positive and negative labels for training.")

raw_cols = list(get_feature_set("thesis_final_13", filtered.columns))
ranker, feature_cols, _ = train_model(
    filtered,
    model_type=model_name,
    feature_set_name=feature_set,
    feature_cols=raw_cols,
    seed=seed,
)

bundle = {
    "ranker": ranker,
    "model": model_name,
    "feature_set": feature_set,
    "feature_columns": feature_cols,
    "candidate_filter": candidate_filter,
    "C": C,
    "seed": seed,
    "max_iter": max_iter,
    "class_weight": class_weight,
}

bundle_path = out_dir / "model_bundle.joblib"
joblib.dump(bundle, bundle_path)

metadata = {
    "model": model_name,
    "feature_set": feature_set,
    "candidate_filter": candidate_filter,
    "n_rows": int(len(filtered)),
    "n_labelled_rows": int(len(labelled)),
    "n_events_labelled": int(labelled.groupby(["movie", "event_id"]).ngroups),
    "bundle_path": str(bundle_path),
}
(out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

print(f"Wrote bundle: {bundle_path}")
print(json.dumps(metadata, indent=2))
PY

  TRAIN_BUNDLE="$TRAIN_OUTPUT_DIR/model_bundle.joblib"
  if [[ ! -f "$TRAIN_BUNDLE" ]]; then
    echo "ERROR: Expected trained model bundle not found: $TRAIN_BUNDLE"
    exit 1
  fi

  RUN_CONFIG_FILE="$TMP_DIR/pipeline_config_with_local_bundle.yaml"
  python - <<PY
from pathlib import Path
import yaml
from pipeline.config import load_yaml_config

src = Path(r"$CONFIG_FILE")
dst = Path(r"$RUN_CONFIG_FILE")
cfg = load_yaml_config(src)
cfg["mode"] = "inference"
lineage = dict(cfg.get("lineage", {}) or {})
lineage["model_bundle_path"] = str(Path(r"$TRAIN_BUNDLE").resolve())
cfg["lineage"] = lineage
with dst.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)
print(f"Wrote run config with local model bundle: {dst}")
PY

  COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
  echo "[Progress][Stage] DONE Train local mov1 subset model"
  echo "[Progress][Overall] $((COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT))% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, $((TOTAL_STAGE_COUNT-COMPLETED_STAGE_COUNT)) remaining)"
  echo
fi

echo "[Progress][Stage] START Run steps 6-8 for mov1"
if [[ -n "${EXPERIMENT_DIR:-}" ]]; then
  python -m pipeline.main_lineage_assignment --config "$RUN_CONFIG_FILE" --experiment-dir "$EXPERIMENT_DIR"
else
  python -m pipeline.main_lineage_assignment --config "$RUN_CONFIG_FILE"
fi
END_TIME=$(date +%s)

COMPLETED_STAGE_COUNT=$((COMPLETED_STAGE_COUNT + 1))
echo "[Progress][Stage] DONE Run steps 6-8 for mov1"
echo "[Progress][Overall] $((COMPLETED_STAGE_COUNT * 100 / TOTAL_STAGE_COUNT))% complete (${COMPLETED_STAGE_COUNT}/${TOTAL_STAGE_COUNT} stages done, $((TOTAL_STAGE_COUNT-COMPLETED_STAGE_COUNT)) remaining)"
echo

RUNTIME=$((END_TIME-START_TIME))
echo "Finished: $(date)"
echo "Runtime: ${RUNTIME}s"
echo "SLURM log: /scratch/$USER/runtime_data/yeast/slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
echo "================================================================================"
