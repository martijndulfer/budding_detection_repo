# Thesis results SLURM (public reproduction)

Scripts in this folder run the **thesis_results_suite** on Habrok.

## Recommended workflow

```bash
source repro.env
bash bin/smoke_test.sh          # offline checks
bash bin/run_e2e.sh             # validate inputs + sbatch bootstrap + suite
```

## Jobs

| Script | GPU | Purpose |
|--------|-----|---------|
| `run_python_edge_bootstrap_and_suite.sh` | Yes (phase 1) | Steps 1–5 for mov1–6, then full suite |
| `run_thesis_results_smoke.sh` | No | 2 combinatorial splits; `crop_percentile` / `merged` |

## Environment

Set in `repro.env` or pass to `sbatch --export=ALL,...`:

- `PRODUCTION_EXPERIMENT_DIR` — pipeline output root
- `CROP_RUN_ROOT` — crop-detail eval trees (built during suite if missing)
- `TARROW_MODEL_EXPERIMENT_DIR` — TArrow checkpoint dir (auto-trained on mov1 if missing)
- `TARROW_TRAIN_MOVIE` — training movie when checkpoint missing (default: mov1)
- `SKIP_TARROW_TRAIN=1` — do not auto-train; require existing checkpoint
- `SKIP_BUDSEG=1` — skip phase 1 when production tree exists
- `MAX_COMBINATIONS`, `ONLY_CROP_DETAIL`, `ONLY_TRACK_VERSION` — subset runs

Default suite config: `pipeline/lineages/mother_assignment/thesis_results/thesis_results_suite.repro.yaml`
