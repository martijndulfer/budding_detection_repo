# Budding detection — public reproduction package

Self-contained export of the budding-detection pipeline and **thesis_results_suite** for Habrok. Given raw movies and manual annotation CSVs, this package runs the end-to-end workflow that produces thesis metrics and figure scripts.

## What you provide

| Input | Location |
|-------|----------|
| Raw movies `mov1.tif` … `mov6.tif` | `$BUDDING_DATA_ROOT/` |
| Per-movie annotations | `$BUDDING_VALIDATION_DATA_ROOT/mov_{1..6}/` |
| TArrow weights (optional) | `$TARROW_MODEL_EXPERIMENT_DIR/model_state.pt` — **trained automatically on mov1 if missing** |

Required annotation files per movie (see `docs/DATA_LAYOUT.md`):

- `early_manual_buds.csv` (or `manual_bud_events.csv`)
- `bud_mother_rois_propagated_long.csv` (or `anchored_mother_roi_long.csv`)

Optional: `manual_bud_like_exclusions.csv`

To create these from scratch, use the Fiji macros in `scripts/imagej/` (`Plugins > Macros > Install...`).

**Note:** Annotations label budding events and mother cells; they do **not** replace pipeline steps 1–5 (TArrow feature extraction, Cellpose segmentation, bud tracking). Those are run automatically from your movies.

## Quick start (Habrok)

```bash
git clone git@github.com:martijndulfer/budding_detection_repo.git budding_detection_repro
cd budding_detection_repro

cp repro.env.example repro.env
# Edit repro.env if your paths differ from defaults.

bash setup.sh                    # venv + scratch dirs + mov configs
source repro.env
source "$BUDDING_VENV/activate_repro_env.sh"

python scripts/validate_user_inputs.py   # check movies + CSVs + TArrow

bash bin/smoke_test.sh           # offline package + pytest smoke test

bash bin/run_e2e.sh              # sbatch full bootstrap + thesis suite
```

After the suite finishes:

```bash
bin/render_figures.sh /scratch/$USER/runtime_data/yeast/thesis_results/experiment_<jobid>/suite
```

## Reproduction tiers

| Tier | Goal | Command |
|------|------|---------|
| **A — Code verify** | Package installs; unit tests pass | `bash bin/smoke_test.sh` |
| **B — Smoke suite** | 2 combinatorial splits, headline condition | `sbatch slurm/thesis_results/run_thesis_results_smoke.sh` |
| **C — Full thesis suite** | All crop details × track versions | `bash bin/run_e2e.sh` |

Headline thesis condition (Results): **`crop_percentile` / merged / `fair_adult_disk_pm1` / `pseudo_extra_trees_q50`**.

## SLURM jobs

| Script | Purpose |
|--------|---------|
| `setup.sh` | Venv + directory layout (can `sbatch setup.sh`) |
| `slurm/thesis_results/run_python_edge_bootstrap_and_suite.sh` | Steps 1–5 per movie + full suite |
| `slurm/thesis_results/run_thesis_results_smoke.sh` | Fast suite smoke (GPU not required for suite phase) |

Environment overrides (pass via `sbatch --export=ALL,...`):

- `SKIP_BUDSEG=1` — skip steps 1–5 if production tree already exists
- `PRODUCTION_EXPERIMENT_DIR`, `CROP_RUN_ROOT`, `OUT_ROOT`
- `OVERWRITE=1`, `REBUILD_UPSTREAM=1`
- `MAX_COMBINATIONS=2`, `ONLY_CROP_DETAIL=crop_percentile`, `ONLY_TRACK_VERSION=merged`

## Directory layout (scratch)

```
/scratch/$USER/
  venv/budding_detection_repro/
  data/yeast/
    mov1.tif … mov6.tif
    mov_1/ … mov_6/          # annotation CSVs
  runtime_data/yeast/
    experiments/repro_production/     # pipeline steps 1–5
    crop_detail_threshold/run_repro/  # crop-detail eval trees
    thesis_results/experiment_<id>/   # suite outputs
```

## Maintaining this export

From the development repo:

```bash
bash public_repro/sync_from_dev.sh
# Re-apply repro-specific paths in thesis_results_suite.repro.yaml if needed.
```

## Citation

If you use this reproduction package, please cite the thesis/report and link to the archived `experiment_30039765` run where applicable.
