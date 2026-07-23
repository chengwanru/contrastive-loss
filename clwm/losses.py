from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor | None = None,
    temperature: float = 0.07,
    in_batch: bool = True,
) -> torch.Tensor:
    """InfoNCE with cosine similarity.

    Args:
        anchor: [B, D] projected F^WM
        positive: [B, D] projected positive action embedding
        negatives: optional [B, K, D] extra negatives (same-task far / cross-task)
        temperature: softmax temperature
        in_batch: if True, use other batch positives as negatives (main source)
    """
    if anchor.ndim != 2 or positive.ndim != 2:
        raise ValueError("anchor and positive must be [B, D]")
    if anchor.shape != positive.shape:
        raise ValueError("anchor and positive shape mismatch")

    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    bsz = anchor.shape[0]
    logits_pos = (anchor * positive).sum(dim=-1, keepdim=True) / temperature  # [B, 1]

    logit_chunks = [logits_pos]

    if in_batch and bsz > 1:
        # Similarity to all batch positives; diagonal is the true positive.
        logits_all = anchor @ positive.t() / temperature  # [B, B]
        # Mask self; keep other batch items as negatives.
        mask = ~torch.eye(bsz, dtype=torch.bool, device=anchor.device)
        logits_in_batch = logits_all.masked_select(mask).view(bsz, bsz - 1)
        logit_chunks.append(logits_in_batch)

    if negatives is not None:
        if negatives.ndim != 3 or negatives.shape[0] != bsz:
            raise ValueError("negatives must be [B, K, D]")
        negatives = F.normalize(negatives, dim=-1)
        logits_extra = (anchor.unsqueeze(1) * negatives).sum(dim=-1) / temperature  # [B, K]
        logit_chunks.append(logits_extra)

    logits = torch.cat(logit_chunks, dim=-1)
    labels = torch.zeros(bsz, dtype=torch.long, device=anchor.device)
    return F.cross_entropy(logits, labels)


def action_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def dimensional_mse(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Split LIBERO 7-DoF action into pos / rot / gripper MSE."""
    if pred.shape[-1] < 7 or target.shape[-1] < 7:
        raise ValueError("Expected action_dim >= 7")
    err = (pred - target) ** 2
    return {
        "mse_pos": err[..., 0:3].mean(),
        "mse_rot": err[..., 3:6].mean(),
        "mse_gripper": err[..., 6:7].mean(),
        "mse_all": err.mean(),
    }


def r2_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Batch R^2 over flattened dims."""
    pred_f = pred.reshape(-1)
    target_f = target.reshape(-1)
    ss_res = ((target_f - pred_f) ** 2).sum()
    ss_tot = ((target_f - target_f.mean()) ** 2).sum()
    return 1.0 - ss_res / (ss_tot + eps)


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, use_in_batch: bool = True) -> None:
        super().__init__()
        self.temperature = temperature
        self.use_in_batch = use_in_batch

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return info_nce_loss(
            anchor,
            positive,
            negatives=negatives,
            temperature=self.temperature,
            in_batch=self.use_in_batch,
        )
