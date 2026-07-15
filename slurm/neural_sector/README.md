# Neural-sector ranker jobs

GPU/CPU jobs for `pipeline.lineages.mother_assignment.neural_sector`.

| Script | Description |
|--------|-------------|
| `smoke_cpu.sh` | CPU smoke test (mov1–2) |
| `lomo.sh` | Full GPU LOMO (mov1–6) |

```bash
sbatch slurm/neural_sector/smoke_cpu.sh
sbatch slurm/neural_sector/lomo.sh
```

See [`pipeline/lineages/mother_assignment/neural_sector/README.md`](../../pipeline/lineages/mother_assignment/neural_sector/README.md).
