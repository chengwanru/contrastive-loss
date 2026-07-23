from __future__ import annotations

"""LIBERO HDF5 IO helpers.

Supports common layouts:
1) One file per demo: .../{task}/demo_xx.hdf5 with top-level `actions` / `obs`
2) Official multi-demo file: .../{task}_demo.hdf5 with `data/demo_*/actions` and `obs/agentview_rgb`
"""

from pathlib import Path
from typing import Any

import numpy as np

from clwm.splits import TrajectoryRef


def _open_demo(f, demo_key: str | None):
    if demo_key is None:
        return f
    if "data" in f and demo_key in f["data"]:
        return f["data"][demo_key]
    if demo_key in f:
        return f[demo_key]
    raise KeyError(f"demo_key={demo_key!r} not found in {f.filename}")


def list_demo_keys(path: Path) -> list[str | None]:
    import h5py

    with h5py.File(path, "r") as f:
        if "data" in f:
            keys = sorted(k for k in f["data"].keys() if str(k).startswith("demo"))
            if keys:
                return keys
        if "actions" in f:
            return [None]
    return [None]


def load_actions(path: str | Path, demo_key: str | None = None) -> np.ndarray:
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        demo = _open_demo(f, demo_key)
        return np.asarray(demo["actions"], dtype=np.float32)


def load_rgb_clip(
    path: str | Path,
    t: int,
    num_frames: int,
    image_size: int,
    demo_key: str | None = None,
    camera: str = "agentview_rgb",
) -> np.ndarray:
    """Load a clip ending at timestep t (inclusive), shape [T, H, W, C], float32 in [0, 1].

    If not enough past frames, left-pad by repeating the first available frame.
    """
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        demo = _open_demo(f, demo_key)
        if "obs" in demo and camera in demo["obs"]:
            rgb = demo["obs"][camera]
        elif camera in demo:
            rgb = demo[camera]
        else:
            raise KeyError(f"Camera {camera!r} not found in {path} demo={demo_key}")

        t = int(np.clip(t, 0, len(rgb) - 1))
        start = max(0, t - num_frames + 1)
        clip = np.asarray(rgb[start : t + 1])  # uint8 or float
        if clip.dtype == np.uint8:
            clip = clip.astype(np.float32) / 255.0
        else:
            clip = clip.astype(np.float32)
            if clip.max() > 1.5:
                clip = clip / 255.0

    if clip.shape[0] < num_frames:
        pad = np.repeat(clip[:1], num_frames - clip.shape[0], axis=0)
        clip = np.concatenate([pad, clip], axis=0)

    clip = _resize_clip(clip, image_size)
    return clip


def _resize_clip(clip: np.ndarray, image_size: int) -> np.ndarray:
    """Resize [T,H,W,C] with PIL if needed."""
    if clip.shape[1] == image_size and clip.shape[2] == image_size:
        return clip.astype(np.float32)
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("Pillow required to resize LIBERO frames") from e

    out = []
    for frame in clip:
        img = Image.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8))
        img = img.resize((image_size, image_size), Image.BILINEAR)
        out.append(np.asarray(img, dtype=np.float32) / 255.0)
    return np.stack(out, axis=0)


def discover_libero_trajectories(libero_root: Path, suite: str) -> list[TrajectoryRef]:
    """Expand each hdf5 demo group into one TrajectoryRef.

    Expected roots:
      {libero_root}/{suite}/**/*.hdf5
    """
    root = Path(libero_root) / suite
    refs: list[TrajectoryRef] = []
    if not root.exists():
        # also allow libero_root already pointing at suite dir
        root = Path(libero_root)
        if not root.exists():
            return refs

    files = sorted(root.rglob("*.hdf5"))
    for f in files:
        task_id = f.parent.name if f.parent != root else f.stem.replace("_demo", "")
        for demo_key in list_demo_keys(f):
            try:
                actions = load_actions(f, demo_key)
                length = int(actions.shape[0])
            except Exception:
                length = 1
            traj_id = f"{f.stem}" if demo_key is None else f"{f.stem}/{demo_key}"
            # Encode demo_key into path using URI-like suffix for reload.
            path = str(f) if demo_key is None else f"{f}::{demo_key}"
            refs.append(
                TrajectoryRef(task_id=str(task_id), traj_id=traj_id, path=path, length=length)
            )
    return refs


def parse_path(path: str) -> tuple[str, str | None]:
    if "::" in path:
        file_path, demo_key = path.split("::", 1)
        return file_path, demo_key
    return path, None


def make_frame_loader(num_frames: int, image_size: int, camera: str = "agentview_rgb"):
    def _loader(ref: TrajectoryRef, t: int) -> np.ndarray:
        file_path, demo_key = parse_path(ref.path)
        return load_rgb_clip(
            file_path,
            t=t,
            num_frames=num_frames,
            image_size=image_size,
            demo_key=demo_key,
            camera=camera,
        )

    return _loader


def frames_to_tensor(frames: np.ndarray) -> "Any":
    """[T,H,W,C] float -> torch [C,T,H,W]."""
    import torch

    x = torch.from_numpy(np.asarray(frames, dtype=np.float32))
    # [T,H,W,C] -> [C,T,H,W]
    return x.permute(3, 0, 1, 2).contiguous()
