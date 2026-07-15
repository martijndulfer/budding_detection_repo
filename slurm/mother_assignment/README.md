# Mother-assignment SLURM jobs

Jobs for `pipeline.lineages.mother_assignment` — ranker training, LOMO evaluation,
feature search, and validation.

| Subfolder | Purpose |
|-----------|---------|
| [`inference/`](inference/README.md) | Validate or score **existing** lineage outputs |
| [`training/`](training/README.md) | Train rankers, LOMO, feature-set search |

Production inference of steps 6–8 is under [`../pipeline/inference/`](../pipeline/inference/README.md).
End-to-end thesis workflows are under [`../pipeline/end_to_end/`](../pipeline/end_to_end/README.md).
