from __future__ import annotations

"""Smoke test: synthetic data + FakeWan, tiny steps, full A/B/C + eval path."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader

from clwm.data import build_datasets_from_config
from clwm.eval_probe import run_eval_for_ckpt
from clwm.losses import info_nce_loss
from clwm.negative_sampler import NegativeSampler
from clwm.splits import split_trajectories
from clwm.train_loop import Trainer, collate_pairs
from clwm.utils import ensure_dir, load_config
import torch


def test_splits_and_negatives():
    split = split_trajectories(50, 0.7, 0.1, 0.2, seed=0)
    assert len(split.train) + len(split.probe_val) + len(split.held_out) == 50
    actions = torch.randn(20, 7).numpy()
    tasks = [f"t{i%3}" for i in range(20)]
    ts = list(range(20))
    sampler = NegativeSampler(tasks, ts, actions, delta_t=3, n_same_task=2, n_cross_task=1)
    neg = sampler.sample_actions([5, 10])
    assert neg.shape == (2, 3, 7)


def test_infonce():
    b, d = 8, 16
    anchor = torch.randn(b, d)
    pos = torch.randn(b, d)
    neg = torch.randn(b, 2, d)
    loss = info_nce_loss(anchor, pos, negatives=neg, temperature=0.07, in_batch=True)
    assert torch.isfinite(loss)


def test_mini_train_eval():
    cfg = load_config(ROOT / "configs/default.yaml")
    cfg["experiment"]["output_dir"] = str(ROOT / "runs_smoke")
    cfg["model"]["use_fake_backbone"] = True
    cfg["train"]["max_steps"] = 4
    cfg["train"]["log_every"] = 1
    cfg["train"]["ckpt_every"] = 4
    cfg["train"]["batch_size"] = 4
    cfg["train"]["grad_accum_steps"] = 1
    cfg["probe"]["max_epochs"] = 2
    cfg["probe"]["seeds"] = [0, 1]
    cfg["probe"]["batch_size"] = 16
    cfg["eval"]["gallery_size"] = 32

    shared = ensure_dir(Path(cfg["experiment"]["output_dir"]) / "_shared")
    # fresh split each smoke run
    for p in shared.glob("*"):
        p.unlink()
    datasets = build_datasets_from_config(cfg, shared, use_synthetic_if_missing=True)
    loader = DataLoader(
        datasets["train"],
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        collate_fn=collate_pairs,
    )

    ckpts = {}
    for group in ("baseline", "contrastive", "direct"):
        trainer = Trainer(cfg, group=group)  # type: ignore[arg-type]
        trainer.fit(loader)
        ckpts[group] = trainer.output_dir / "ckpt_step4.pt"
        assert ckpts[group].exists()

    eval_out = run_eval_for_ckpt(cfg, ckpts["contrastive"], datasets)
    assert "linear" in eval_out["probes"]
    assert "retrieval@1" in eval_out["retrieval"]
    print(json.dumps({"ok": True, "eval_keys": list(eval_out.keys()), "n_pairs": datasets["n_pairs"]}, indent=2))


def main():
    test_splits_and_negatives()
    test_infonce()
    test_mini_train_eval()
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
