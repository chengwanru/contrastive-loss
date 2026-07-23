from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """Shallow projection for InfoNCE. Keep capacity low to reduce shortcut learning."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 128,
        hidden_dim: int = 256,
        kind: str = "mlp",
    ) -> None:
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(in_dim, out_dim)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            raise ValueError(f"Unknown projection type: {kind}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionEncoder(nn.Module):
    """Encode continuous action vector into contrastive embedding space."""

    def __init__(self, action_dim: int = 7, hidden_dim: int = 256, out_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.net(action)


class ActionHead(nn.Module):
    """Shallow regressor used only while training group C (direct aux). Discarded at eval."""

    def __init__(self, in_dim: int, action_dim: int = 7, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, action_dim: int = 7) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, action_dim)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class MLPProbe(nn.Module):
    def __init__(self, in_dim: int, action_dim: int = 7, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


class FeatureExtractor:
    """Capture an intermediate activation from a named / indexed transformer block.

    Usage:
        extractor = FeatureExtractor(transformer, block_index=-3, pooling="mean")
        with extractor:
            out = transformer(...)
        feat = extractor.pop()
    """

    def __init__(self, module: nn.Module, block_index: int = -3, pooling: str = "mean") -> None:
        self.module = module
        self.block_index = block_index
        self.pooling = pooling
        self._handle = None
        self._feat: torch.Tensor | None = None
        self.blocks = self._resolve_blocks(module)
        if not self.blocks:
            raise RuntimeError("Could not find transformer blocks on module")
        idx = block_index if block_index >= 0 else len(self.blocks) + block_index
        if idx < 0 or idx >= len(self.blocks):
            raise IndexError(f"block_index={block_index} out of range for {len(self.blocks)} blocks")
        self.target = self.blocks[idx]

    @staticmethod
    def _resolve_blocks(module: nn.Module) -> list[nn.Module]:
        # Prefer unwrapping PEFT wrappers before searching for DiT blocks.
        try:
            from clwm.wan_train import unwrap_model

            module = unwrap_model(module)
        except Exception:
            pass
        for attr in ("blocks", "transformer_blocks", "layers"):
            if hasattr(module, attr):
                seq = getattr(module, attr)
                if isinstance(seq, (nn.ModuleList, list, tuple)) and len(seq) > 0:
                    return list(seq)
        candidates: list[list[nn.Module]] = []
        for child in module.children():
            if isinstance(child, nn.ModuleList) and len(child) >= 4:
                candidates.append(list(child))
        if candidates:
            return max(candidates, key=len)
        return []

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        # Accept common transformer layouts; default token layout is [B, N, C].
        if x.ndim == 2:
            return x
        if x.ndim == 3:
            # [B, N, C] (standard) or [B, C, N] (channels-first tokens)
            if x.shape[1] < x.shape[2]:
                return x.mean(dim=1)
            return x.mean(dim=-1)
        if x.ndim == 4:
            # [B, H, W, C] vs [B, C, H, W]
            if x.shape[-1] < x.shape[1]:
                return x.mean(dim=(1, 2))
            return x.mean(dim=(2, 3))
        return x.reshape(x.shape[0], x.shape[1], -1).mean(dim=-1)

    def _hook(self, _module: nn.Module, _inp, out):
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        if not torch.is_tensor(tensor):
            raise TypeError(f"Hooked output is not a tensor: {type(tensor)}")
        if self.pooling == "mean":
            self._feat = self._pool(tensor)
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

    def __enter__(self):
        self._feat = None
        self._handle = self.target.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False

    def pop(self) -> torch.Tensor:
        if self._feat is None:
            raise RuntimeError("No feature captured; did the forward pass hit the target block?")
        feat = self._feat
        self._feat = None
        return feat
