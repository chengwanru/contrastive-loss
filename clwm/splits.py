from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class TrajectoryRef:
    task_id: str
    traj_id: str
    path: str
    length: int


@dataclass
class SplitIndices:
    train: list[int]
    probe_val: list[int]
    held_out: list[int]

    def to_dict(self) -> dict[str, list[int]]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, list[int]]) -> "SplitIndices":
        return cls(train=d["train"], probe_val=d["probe_val"], held_out=d["held_out"])


def split_trajectories(
    n: int,
    train_ratio: float = 0.70,
    probe_val_ratio: float = 0.10,
    held_out_ratio: float = 0.20,
    seed: int = 42,
) -> SplitIndices:
    if abs(train_ratio + probe_val_ratio + held_out_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    n_train = int(n * train_ratio)
    n_val = int(n * probe_val_ratio)
    train = perm[:n_train]
    probe_val = perm[n_train : n_train + n_val]
    held_out = perm[n_train + n_val :]
    if not held_out and n > 0:
        # Ensure held_out non-empty for tiny smoke datasets.
        held_out = [train.pop()] if len(train) > 1 else [probe_val.pop()]
    return SplitIndices(train=train, probe_val=probe_val, held_out=held_out)


def save_split(path: str | Path, split: SplitIndices, meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"split": split.to_dict(), "meta": meta or {}}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split(path: str | Path) -> SplitIndices:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitIndices.from_dict(payload["split"])


class ActionScaler:
    """Per-dimension standardization fitted on train split only."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, eps: float = 1e-6) -> None:
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), eps)

    @classmethod
    def fit(cls, actions: np.ndarray) -> "ActionScaler":
        actions = np.asarray(actions, dtype=np.float32)
        return cls(mean=actions.mean(axis=0), std=actions.std(axis=0))

    def transform(self, actions: np.ndarray | Sequence[float]) -> np.ndarray:
        x = np.asarray(actions, dtype=np.float32)
        return (x - self.mean) / self.std

    def inverse(self, actions: np.ndarray | Sequence[float]) -> np.ndarray:
        x = np.asarray(actions, dtype=np.float32)
        return x * self.std + self.mean

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> "ActionScaler":
        data = np.load(path)
        return cls(mean=data["mean"], std=data["std"])
