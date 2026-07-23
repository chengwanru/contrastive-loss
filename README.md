# Contrastive Loss for Action-Relevant World Model Representations

Minimal verification: does action-supervised contrastive (and direct MSE) loss improve action-recoverability of Wan2.2-TI2V-5B intermediate features on LIBERO `libero_spatial`?

See:

- `Gap1_最小验证实验计划.md` — short plan
- `Handoff_实验完整说明.md` — implementation handoff

## Groups

| ID | Script | Loss |
|---|---|---|
| A | `scripts/train_baseline.py` | recon |
| B | `scripts/train_contrastive.py` | recon + InfoNCE |
| C | `scripts/train_direct.py` | recon + action MSE |

Eval: `scripts/eval_probe.py` (linear probe primary, MLP aux, retrieval@1/5).

## Workflow

1. **Dev machine**：改代码、跑 `python scripts/smoke_test.py`（FakeWan + 合成数据）。
2. **`git push` → GPU 机 `git pull`**。
3. **GPU 机**：环境配置 + LIBERO 数据下载 + Wan 权重下载，再正式训练。  
   详见 [`docs/GPU_NEXT_STEPS.md`](docs/GPU_NEXT_STEPS.md)。

```bash
# GPU 机（权重与数据就绪后）
pip install -r requirements.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 将 configs/default.yaml 中 use_fake_backbone 设为 false，并填写 libero_root / f_wm

python scripts/train_baseline.py --config configs/default.yaml
python scripts/train_contrastive.py --config configs/default.yaml
python scripts/train_direct.py --config configs/default.yaml
python scripts/eval_probe.py --config configs/default.yaml \
  --ckpt runs/baseline/ckpt_step5000.pt --group baseline
```