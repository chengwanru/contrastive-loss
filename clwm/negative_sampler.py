from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class NegativeBatch:
    """Extra negatives beyond in-batch: [B, K, action_dim]."""

    actions: torch.Tensor


class NegativeSampler:
    """Online negatives: same-task far timesteps (primary) + limited cross-task (aux).

    In-batch negatives are handled inside InfoNCE; this sampler only builds *extra* negatives.
    """

    def __init__(
        self,
        task_ids: list[str],
        timesteps: list[int],
        actions: np.ndarray,
        delta_t: int = 10,
        n_same_task: int = 2,
        n_cross_task: int = 1,
        seed: int = 0,
    ) -> None:
        if len(task_ids) != len(actions) or len(timesteps) != len(actions):
            raise ValueError("task_ids, timesteps, actions length mismatch")
        self.task_ids = list(task_ids)
        self.timesteps = np.asarray(timesteps, dtype=np.int64)
        self.actions = np.asarray(actions, dtype=np.float32)
        self.delta_t = int(delta_t)
        self.n_same_task = int(n_same_task)
        self.n_cross_task = int(n_cross_task)
        self.rng = np.random.default_rng(seed)

        self._by_task: dict[str, np.ndarray] = {}
        for i, tid in enumerate(self.task_ids):
            self._by_task.setdefault(tid, []).append(i)
        self._by_task = {k: np.asarray(v, dtype=np.int64) for k, v in self._by_task.items()}
        self._all_idx = np.arange(len(self.actions), dtype=np.int64)

    def sample_indices(self, index: int) -> list[int]:
        tid = self.task_ids[index]
        t = int(self.timesteps[index])
        chosen: list[int] = []

        same = self._by_task[tid]
        far = same[np.abs(self.timesteps[same] - t) >= self.delta_t]
        far = far[far != index]
        if len(far) == 0:
            far = same[same != index]
        if len(far) > 0 and self.n_same_task > 0:
            replace = len(far) < self.n_same_task
            pick = self.rng.choice(far, size=self.n_same_task, replace=replace)
            chosen.extend(int(x) for x in pick)

        if self.n_cross_task > 0:
            cross_pool = []
            for other_tid, idxs in self._by_task.items():
                if other_tid == tid:
                    continue
                cross_pool.append(idxs)
            if cross_pool:
                cross = np.concatenate(cross_pool)
                replace = len(cross) < self.n_cross_task
                pick = self.rng.choice(cross, size=self.n_cross_task, replace=replace)
                chosen.extend(int(x) for x in pick)

        return chosen

    def sample_actions(self, indices: list[int]) -> np.ndarray:
        """Return [B, K, D] extras. K may be 0 if configured with zero extras."""
        k = self.n_same_task + self.n_cross_task
        if k == 0:
            return np.zeros((len(indices), 0, self.actions.shape[-1]), dtype=np.float32)
        out = np.zeros((len(indices), k, self.actions.shape[-1]), dtype=np.float32)
        for row, idx in enumerate(indices):
            neg_idx = self.sample_indices(idx)
            # Pad / truncate to fixed K for batching.
            if len(neg_idx) < k:
                neg_idx = neg_idx + [idx] * (k - len(neg_idx))
            neg_idx = neg_idx[:k]
            out[row] = self.actions[neg_idx]
        return out

    def sample_torch(self, indices: list[int], device: torch.device | None = None) -> torch.Tensor:
        arr = self.sample_actions(indices)
        tensor = torch.from_numpy(arr)
        if device is not None:
            tensor = tensor.to(device)
        return tensor
