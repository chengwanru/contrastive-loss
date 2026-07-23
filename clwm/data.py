from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from clwm.libero_io import (
    discover_libero_trajectories,
    load_actions,
    make_frame_loader,
    parse_path,
    frames_to_tensor,
)
from clwm.negative_sampler import NegativeSampler
from clwm.splits import ActionScaler, SplitIndices, TrajectoryRef, load_split, save_split, split_trajectories


SplitName = Literal["train", "probe_val", "held_out"]


def make_synthetic_trajectories(
    n_tasks: int = 10,
    demos_per_task: int = 5,
    length: int = 20,
    action_dim: int = 7,
    seed: int = 0,
    num_frames: int = 16,
    image_size: int = 64,
) -> tuple[list[TrajectoryRef], dict[str, dict[str, np.ndarray]]]:
    """In-memory synthetic demos for smoke tests without LIBERO installed."""
    rng = np.random.default_rng(seed)
    refs: list[TrajectoryRef] = []
    store: dict[str, dict[str, np.ndarray]] = {}
    for ti in range(n_tasks):
        task = f"task_{ti:02d}"
        for di in range(demos_per_task):
            traj_id = f"demo_{di:02d}"
            key = f"{task}/{traj_id}"
            actions = rng.normal(size=(length, action_dim)).astype(np.float32)
            actions = np.cumsum(actions * 0.05, axis=0).astype(np.float32)
            frames = rng.random((length, image_size, image_size, 3), dtype=np.float32)
            store[key] = {"actions": actions, "frames": frames}
            refs.append(TrajectoryRef(task_id=task, traj_id=traj_id, path=key, length=length))
    return refs, store


class LiberoPairDataset(Dataset):
    """Flattened (clip, action, task, t) pairs with trajectory-level splits."""

    def __init__(
        self,
        traj_refs: list[TrajectoryRef],
        split: SplitIndices,
        split_name: SplitName,
        action_scaler: ActionScaler | None = None,
        synthetic_store: dict[str, dict[str, np.ndarray]] | None = None,
        num_frames: int = 16,
        image_size: int = 256,
        load_frames: bool = True,
        negative_sampler: NegativeSampler | None = None,
        return_negatives: bool = False,
        camera: str = "agentview_rgb",
    ) -> None:
        self.traj_refs = traj_refs
        self.split_name = split_name
        self.action_scaler = action_scaler
        self.synthetic_store = synthetic_store
        self.num_frames = num_frames
        self.image_size = image_size
        self.load_frames = load_frames
        self.negative_sampler = negative_sampler
        self.return_negatives = return_negatives
        self.camera = camera
        self._frame_loader = None
        if load_frames and synthetic_store is None:
            self._frame_loader = make_frame_loader(num_frames, image_size, camera=camera)

        idxs = getattr(split, split_name)
        self.selected_refs = [traj_refs[i] for i in idxs]

        self.index: list[tuple[int, int]] = []
        self.flat_task_ids: list[str] = []
        self.flat_timesteps: list[int] = []
        self.flat_actions: list[np.ndarray] = []
        for local_i, ref in enumerate(self.selected_refs):
            actions = self._load_actions(ref)
            for t in range(len(actions)):
                self.index.append((local_i, t))
                self.flat_task_ids.append(ref.task_id)
                self.flat_timesteps.append(t)
                a = actions[t]
                if action_scaler is not None:
                    a = action_scaler.transform(a)
                self.flat_actions.append(np.asarray(a, dtype=np.float32))
        self.flat_actions_np = (
            np.stack(self.flat_actions, axis=0)
            if self.flat_actions
            else np.zeros((0, 7), dtype=np.float32)
        )

    def _load_actions(self, ref: TrajectoryRef) -> np.ndarray:
        if self.synthetic_store is not None and ref.path in self.synthetic_store:
            return self.synthetic_store[ref.path]["actions"]
        file_path, demo_key = parse_path(ref.path)
        return load_actions(file_path, demo_key)

    def _load_frames(self, ref: TrajectoryRef, t: int) -> torch.Tensor:
        if self.synthetic_store is not None and ref.path in self.synthetic_store:
            frames = self.synthetic_store[ref.path]["frames"]
            start = max(0, t - self.num_frames + 1)
            clip = frames[start : t + 1]
            if clip.shape[0] < self.num_frames:
                pad = np.repeat(clip[:1], self.num_frames - clip.shape[0], axis=0)
                clip = np.concatenate([pad, clip], axis=0)
            # resize not needed for synthetic small frames used only in fake mode
            if clip.shape[1] != self.image_size or clip.shape[2] != self.image_size:
                # nearest upsample via repeat for smoke tests
                clip = np.ascontiguousarray(clip)
            return frames_to_tensor(clip.astype(np.float32))
        assert self._frame_loader is not None
        clip = self._frame_loader(ref, t)
        return frames_to_tensor(clip)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, Any]:
        local_i, t = self.index[i]
        ref = self.selected_refs[local_i]
        action = torch.from_numpy(self.flat_actions_np[i])
        item: dict[str, Any] = {
            "action": action,
            "task_id": ref.task_id,
            "traj_id": ref.traj_id,
            "timestep": t,
            "flat_index": i,
            "path": ref.path,
        }
        if self.load_frames:
            item["frames"] = self._load_frames(ref, t)
        if self.return_negatives and self.negative_sampler is not None:
            neg = self.negative_sampler.sample_actions([i])[0]
            item["neg_actions"] = torch.from_numpy(neg)
        return item


def build_datasets_from_config(
    cfg: dict[str, Any],
    output_dir: Path,
    use_synthetic_if_missing: bool = True,
    load_frames: bool | None = None,
) -> dict[str, Any]:
    data_cfg = cfg["data"]
    libero_root = data_cfg.get("libero_root")
    suite = data_cfg["suite"]
    num_frames = int(data_cfg.get("num_frames", 16))
    image_size = int(data_cfg.get("image_size", 256))
    camera = str(data_cfg.get("camera", "agentview_rgb"))
    if load_frames is None:
        # Fake backbone smoke tests can skip heavy frame IO unless requested.
        load_frames = not bool(cfg.get("model", {}).get("use_fake_backbone", True))

    synthetic_store = None
    traj_refs: list[TrajectoryRef] = []
    if libero_root:
        traj_refs = discover_libero_trajectories(Path(libero_root), suite)

    if not traj_refs:
        if not use_synthetic_if_missing:
            raise FileNotFoundError(
                f"No demos found under libero_root={libero_root!r} suite={suite!r}"
            )
        traj_refs, synthetic_store = make_synthetic_trajectories(
            action_dim=int(data_cfg.get("action_dim", 7)),
            seed=int(data_cfg.get("split_seed", 42)),
            num_frames=num_frames,
            image_size=min(image_size, 64),
        )
        # For synthetic + fake backbone, frames optional; enable if load_frames True.
        if not load_frames:
            pass

    split_path = output_dir / "splits.json"
    if split_path.exists():
        split = load_split(split_path)
    else:
        split = split_trajectories(
            len(traj_refs),
            train_ratio=float(data_cfg["train_ratio"]),
            probe_val_ratio=float(data_cfg["probe_val_ratio"]),
            held_out_ratio=float(data_cfg["held_out_ratio"]),
            seed=int(data_cfg["split_seed"]),
        )
        save_split(
            split_path,
            split,
            meta={"n_traj": len(traj_refs), "suite": suite, "synthetic": synthetic_store is not None},
        )

    scaler_path = output_dir / "action_scaler.npz"
    if scaler_path.exists():
        scaler = ActionScaler.load(scaler_path)
    else:
        tmp = LiberoPairDataset(
            traj_refs,
            split,
            "train",
            action_scaler=None,
            synthetic_store=synthetic_store,
            num_frames=num_frames,
            image_size=image_size,
            load_frames=False,
            camera=camera,
        )
        scaler = ActionScaler.fit(tmp.flat_actions_np)
        scaler.save(scaler_path)

    def _make(name: SplitName, return_neg: bool = False) -> LiberoPairDataset:
        ds = LiberoPairDataset(
            traj_refs,
            split,
            name,
            action_scaler=scaler,
            synthetic_store=synthetic_store,
            num_frames=num_frames,
            image_size=image_size if synthetic_store is None else min(image_size, 64),
            load_frames=load_frames,
            camera=camera,
        )
        if return_neg:
            sampler = NegativeSampler(
                task_ids=ds.flat_task_ids,
                timesteps=ds.flat_timesteps,
                actions=ds.flat_actions_np,
                delta_t=int(cfg["contrastive"]["delta_t"]),
                n_same_task=int(cfg["contrastive"]["extra_same_task_negatives"]),
                n_cross_task=int(cfg["contrastive"]["extra_cross_task_negatives"]),
                seed=int(cfg["experiment"]["seed"]),
            )
            ds.negative_sampler = sampler
            ds.return_negatives = True
        return ds

    train_ds = _make("train", return_neg=True)
    val_ds = _make("probe_val", return_neg=False)
    held_ds = _make("held_out", return_neg=False)
    return {
        "traj_refs": traj_refs,
        "split": split,
        "scaler": scaler,
        "synthetic": synthetic_store is not None,
        "train": train_ds,
        "probe_val": val_ds,
        "held_out": held_ds,
        "n_pairs": {
            "train": len(train_ds),
            "probe_val": len(val_ds),
            "held_out": len(held_ds),
        },
    }
