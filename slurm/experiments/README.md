# Experiment SLURM jobs

Isolated scratch runs that do **not** overwrite production `eval_mov*` trees unless
explicitly configured. Outputs go under `/scratch/$USER/runtime_data/yeast/...`.

| Subfolder | Topic |
|-----------|--------|
| [`crop_detail/`](crop_detail/README.md) | Post-track local threshold mask refinement |
| [`tap_residual/`](tap_residual/README.md) | TAP residual σ/threshold sweeps, top-hat, seeded detail |
| [`bud_detection/`](bud_detection/README.md) | Layered bud-detection optimization |
| [`cell_segmentation/`](cell_segmentation/README.md) | Cellpose ROI sweeps with frozen bud anchor |

Mother-assignment experiment jobs (LOMO, feature search) live under
[`../mother_assignment/`](../mother_assignment/README.md).
