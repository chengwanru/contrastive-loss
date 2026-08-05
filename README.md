# Contrastive Loss for Action-Relevant World Model Representations

Minimal verification: does action-supervised contrastive (and direct MSE) loss improve action-recoverability of Wan2.2-TI2V-5B intermediate features on LIBERO `libero_spatial`?

## Groups

| ID | Script | Loss |
|---|---|---|
| A | `scripts/train_baseline.py` | recon |
| B | `scripts/train_contrastive.py` | recon + InfoNCE |
| C | `scripts/train_direct.py` | recon + action MSE |

Eval: `scripts/eval_probe.py` (linear probe primary, MLP aux, retrieval@1/5).


