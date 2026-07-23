from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader

from clwm.data import build_datasets_from_config
from clwm.train_loop import Trainer, collate_pairs
from clwm.utils import ensure_dir, load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--fake-backbone", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    cfg.setdefault("model", {})["use_fake_backbone"] = True if args.fake_backbone else cfg.get("model", {}).get(
        "use_fake_backbone", True
    )
    cfg["contrastive"]["enabled"] = True

    shared = ensure_dir(Path(cfg["experiment"]["output_dir"]) / "_shared")
    datasets = build_datasets_from_config(cfg, shared)
    loader = DataLoader(
        datasets["train"],
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_pairs,
    )
    print({"group": "contrastive", "synthetic_data": datasets["synthetic"], "n_pairs": datasets["n_pairs"]})
    trainer = Trainer(cfg, group="contrastive")
    baseline_log = Path(cfg["experiment"]["output_dir"]) / "baseline" / "train_log.jsonl"
    trainer.fit(loader, baseline_log=baseline_log)


if __name__ == "__main__":
    main()
