# Self-supervised sector-phase learning

Neural experiment suite for **polar ring sectors around TAP bud sites**. Trains on
TAP bud tracks and TrackPy cell tracks only; ROI anchor labels are used for
evaluation only.

## Approach

1. Extract a polar annular band around each TAP-derived bud site.
2. Sample angular sectors and label each frame with event phase: pre / birth / post
   (from τ = frame − t_birth).
3. Train `SectorPhaseNet` to predict phase from sector tensors
   (`T × C × R × Wθ`, channels: raw, prebirth-subtracted, temporal diff).
4. At inference, build an angular evidence map and score mother candidates at
   their angle relative to the bud site.

## Run

```bash
# CPU smoke test (mov1 + mov2)
sbatch scripts/slurm_run_neural_sector_smoke_cpu.sh

# Or interactively
bash scripts/run_neural_sector_smoke_cpu.sh

# Full LOMO (mov1–mov6, GPU)
sbatch scripts/slurm_run_neural_sector_lomo.sh

# Or interactively on a GPU node
bash scripts/run_neural_sector_lomo.sh

# Full LOMO (CLI)
python -m mother_assignment.neural_sector.run_lomo \
  --config pipeline/lineages/mother_assignment/neural_sector/sector_lomo_mov1_mov6.json \
  --out /scratch/$USER/runtime_data/yeast/neural_sector_lomo_mov1_6
```

Set `PYTHONPATH=pipeline/lineages` and use Python ≥ 3.10
(`/scratch/$USER/venv/budding_detection/bin/python` on Hábrók).

## Smoke-test config (`sector_smoke_cpu_mov1_mov2.json`)

| Key | Smoke value | Why |
|-----|-------------|-----|
| `epochs` | 12 | Enough training for a meaningful checkpoint |
| `val_fraction` | 0.15 | Inner val split on train movie for model selection |
| `checkpoint_mode` | auto | `val_loss` when val split exists, else best `train_loss` |
| `sectors_per_event_train` | 16 | More angular coverage per event |
| `early_stop_patience` | 4 | Stop when val loss plateaus |
| `device` | cpu | No GPU required for smoke |

Slurm wrapper requests **1 CPU / 8G** (single-threaded PyTorch).

## Outputs

- `event_index.csv` — indexed budding events
- `lomo_phase_classification_summary.csv` — per-fold frame-level phase accuracy
- `lomo_baseline_summary.csv` — angular |post−pre| baseline top-k
- `lomo_mother_ranking_summary.csv` — neural angular-evidence mother top-k

## Config

See `sector_smoke_cpu_mov1_mov2.json` and `config.py` (`DEFAULT_SECTOR`).

Per-movie `anchors_csv` (e.g. `bud_mother_rois_propagated_long.csv`) supplies
mother labels for eval only via `centroid_anchor_labelling`.
