# End-to-end pipeline workflows

Multi-phase jobs combining budding/segmentation, sweep winners, inference, and/or LOMO
mother-assignment evaluation.

| Script | Description |
|--------|-------------|
| `budseg_then_lomo_splits.sh` | Phase A: steps 1–5 all movies → Phase B: LOMO split suite + bootstrap CIs |
| `sweep_winner_inference_lomo.sh` | Apply bud+cell sweep winners → infer and/or LOMO (`PHASE=infer\|lomo\|all`) |
| `thesis_experiments_both_models.sh` | Full interpretable mother-assignment thesis matrix |
| `bud_winner_apply_mov16.sh` | Wrapper: mov16 sweep winners on mov1–6 + track summary |
| `bud_winner_test_mov1.sh` | Single-movie winner overlay test (mov1) |

**Examples:**
```bash
sbatch slurm/pipeline/end_to_end/budseg_then_lomo_splits.sh delta_1
PHASE=lomo sbatch slurm/pipeline/end_to_end/sweep_winner_inference_lomo.sh delta_1
sbatch slurm/pipeline/end_to_end/thesis_experiments_both_models.sh
```
