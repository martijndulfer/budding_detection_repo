#!/usr/bin/env bash
#SBATCH --time=04:00:00
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=bio_robust_cmp
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# LOMO comparison: bio_core vs bio_robust vs thesis_final_13 (mov1-6)
# ==============================================================================
#
# Compares five feature sets on the same labelled candidate table:
#   - bio_core_8
#   - bio_core_10_with_deformation
#   - bio_robust_15
#   - bio_robust_20
#   - thesis_final_13
#
# Skips candidate rebuild by default (reuses prior full feature table).
#
# Usage:
#   sbatch scripts/slurm_lomo_bio_robust_comparison_mov16.sh
#   sbatch scripts/slurm_lomo_bio_robust_comparison_mov16.sh delta_1
#
# Environment overrides:
#   REUSE_CANDIDATES_LABELLED_CSV=...  labelled table from a prior run
#   RESUME_RUN_DIR=...                 manifest from a prior run
#   RUN_NAME=...                       output experiment name
#   SKIP_PHASE1=1                      default
#   SKIP_CANDIDATE_REBUILD=1           default
#
# Example (reuse job 29345072 artifacts):
#   REUSE_CANDIDATES_LABELLED_CSV=/scratch/$USER/runtime_data/yeast/experiments/bio_lomo_feature_sets_29345072/interpretable_candidates_anchor_labelled.csv \
#   RESUME_RUN_DIR=/scratch/$USER/runtime_data/yeast/tmp/bio_lomo_feature_sets_29345072 \
#   sbatch scripts/slurm_lomo_bio_robust_comparison_mov16.sh delta_1
# ==============================================================================

set -euo pipefail

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
SCRATCH_ROOT="/scratch/${USER}/runtime_data/yeast"

export SKIP_PHASE1="${SKIP_PHASE1:-1}"
export SKIP_CANDIDATE_REBUILD="${SKIP_CANDIDATE_REBUILD:-1}"
export RUN_NAME="${RUN_NAME:-bio_robust_comparison_${SLURM_JOB_ID:-local}}"
export FEATURE_SETS="bio_core_8 bio_core_10_with_deformation bio_robust_15 bio_robust_20 thesis_final_13 stable_features_v3"

export REUSE_CANDIDATES_LABELLED_CSV="${REUSE_CANDIDATES_LABELLED_CSV:-$SCRATCH_ROOT/experiments/bio_lomo_feature_sets_29345072/interpretable_candidates_anchor_labelled.csv}"
export RESUME_RUN_DIR="${RESUME_RUN_DIR:-$SCRATCH_ROOT/tmp/bio_lomo_feature_sets_29345072}"

exec bash "$WORK_DIR/slurm/mother_assignment/training/lomo_bio_feature_sets_mov16.sh" "${1:-delta_1}" "${2:-}"
