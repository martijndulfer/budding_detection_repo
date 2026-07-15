# Production pipeline SLURM jobs

Jobs that run the main 1–8 pipeline (`pipeline.main`, `pipeline.main_budding_segmentation`,
`pipeline.main_lineage_assignment`) on production configs under `configs/`.

| Subfolder | When to use |
|-----------|-------------|
| [`pipeline/inference/`](inference/README.md) | Frozen TArrow + pretrained mother bundle; `mode: inference` |
| [`training/`](training/README.md) | Full runs including training paths |
| [`mother_assignment/`](mother_assignment/README.md) | Thesis-aligned mother bundle train + steps 6–8 infer |
| [`end_to_end/`](end_to_end/README.md) | Chained phases: sweeps → winners → infer/LOMO, thesis suites |
| [`thesis_results/`](../thesis_results/README.md) | Thesis suite; Python-edge bootstrap + full evaluation |

See also [`docs/pipeline_flow.md`](../docs/pipeline_flow.md) for phase numbering and
[`docs/pipeline_architecture.md`](../docs/pipeline_architecture.md) for the architecture diagram.
