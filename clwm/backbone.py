from __future__ import annotations

"""Wan2.2 backbone helpers: load pipeline, attach LoRA, fake backbone for smoke tests."""

from typing import Any

import torch
import torch.nn as nn

from clwm.wan_train import infer_hidden_dim, load_wan_bundle, unwrap_model


class FakeWanBackbone(nn.Module):
    """Lightweight stand-in for unit / smoke tests without downloading Wan weights."""

    def __init__(self, hidden_dim: int = 128, n_blocks: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_blocks)
            ]
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)

    def flow_matching_loss(self, x: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x)
        t = torch.rand(x.shape[0], device=x.device, dtype=x.dtype).view(-1, 1, 1)
        xt = (1 - t) * x + t * noise
        pred = self.forward(xt)
        target = noise - x
        return nn.functional.mse_loss(pred, target)


def try_load_wan_transformer(pretrained: str, torch_dtype=None, device=None) -> dict[str, Any]:
    """Load full Wan bundle (transformer + vae + text stack)."""
    return load_wan_bundle(pretrained, torch_dtype=torch_dtype, device=device)


def attach_lora(transformer: nn.Module, lora_cfg: dict[str, Any]) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    # Freeze base weights; LoRA adapters remain trainable.
    transformer.requires_grad_(False)
    config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg.get("dropout", 0.0)),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
    )
    return get_peft_model(transformer, config)


def resolve_trainable_params(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def list_transformer_blocks(transformer: nn.Module) -> list[str]:
    base = unwrap_model(transformer)
    for attr in ("blocks", "transformer_blocks", "layers"):
        if hasattr(base, attr):
            seq = getattr(base, attr)
            return [f"{attr}.{i}: {type(m).__name__}" for i, m in enumerate(seq)]
    return []


__all__ = [
    "FakeWanBackbone",
    "try_load_wan_transformer",
    "attach_lora",
    "resolve_trainable_params",
    "list_transformer_blocks",
    "infer_hidden_dim",
    "unwrap_model",
]
