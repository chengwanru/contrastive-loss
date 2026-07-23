# Contrastive Loss for Action-Relevant World Model Representations

Minimal verification: does action-supervised contrastive (and direct MSE) loss improve action-recoverability of Wan2.2-TI2V-5B intermediate features on LIBERO `libero_spatial`?

See:

- `Gap1_最小验证实验计划.md` — short plan
- `Handoff_实验完整说明.md` — implementation handoff
- `docs/GPU_NEXT_STEPS.md` — cluster setup, **model/data download**, job submit

## Groups

| ID | Script | Loss |
|---|---|---|
| A | `scripts/train_baseline.py` | recon |
| B | `scripts/train_contrastive.py` | recon + InfoNCE |
| C | `scripts/train_direct.py` | recon + action MSE |

Eval: `scripts/eval_probe.py` (linear probe primary, MLP aux, retrieval@1/5).

## Workflow

1. **Dev machine**: edit code, run `python scripts/smoke_test.py`.
2. **`git push` → cluster `git pull`**.
3. **Cluster**: env + download Wan/LIBERO + **submit training jobs** (do not train on login nodes).  
   Details: [`docs/GPU_NEXT_STEPS.md`](docs/GPU_NEXT_STEPS.md).

```bash
# Edit configs/default.yaml first: libero_root / pretrained / use_fake_backbone=false
# Slurm example (other platforms: put the same python entrypoints in your job launcher)
sbatch scripts/slurm_train.sh baseline
sbatch scripts/slurm_train.sh contrastive
sbatch scripts/slurm_train.sh direct
sbatch scripts/slurm_train.sh eval baseline runs/baseline/ckpt_step5000.pt
```
