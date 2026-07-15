# Mother-assignment training jobs

Train rankers, run LOMO cross-validation, and search feature sets. Requires labelled
candidate tables or existing `eval_mov*` artifacts.

| Script | Description |
|--------|-------------|
| `lomo_bio_feature_sets_mov16.sh` | LOMO on bio feature sets (mov1–6) |
| `lomo_bio_robust_comparison_mov16.sh` | Compare bio_core vs bio_robust vs thesis_final_13 |
| `search_optimal_feature_sets.sh` | Beam/greedy feature-subset search |
| `analyze_stable_v3_pruning.sh` | Data-driven stable_v3 pruning analysis |
| `label_free_ranking_experiments.sh` | Untrained / self-supervised ranking baselines |
| `mother_ranking_benchmark.sh` | Benchmark multiple rankers on one candidate table |
| `candidate_generation_sweep.sh` | Grid over nearest-bud-site candidate params |

```bash
sbatch slurm/mother_assignment/training/lomo_bio_feature_sets_mov16.sh delta_1
RUN_LOMO=1 sbatch slurm/mother_assignment/training/analyze_stable_v3_pruning.sh
```
