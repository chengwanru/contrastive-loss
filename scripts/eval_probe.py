from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clwm.data import build_datasets_from_config
from clwm.eval_probe import run_eval_for_ckpt, save_results
from clwm.utils import ensure_dir, load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--group", type=str, default=None, help="Optional label for output folder")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    shared = ensure_dir(Path(cfg["experiment"]["output_dir"]) / "_shared")
    datasets = build_datasets_from_config(cfg, shared)

    ckpt = Path(args.ckpt)
    results = run_eval_for_ckpt(cfg, ckpt, datasets)
    group = args.group or results.get("group") or "unknown"
    out_dir = ensure_dir(Path(cfg["experiment"]["output_dir"]) / group / "eval")
    out_path = out_dir / f"eval_{ckpt.stem}.json"
    save_results(out_path, results)
    print(json.dumps({"saved": str(out_path), "summary": {
        "linear": results["probes"]["linear"]["summary"],
        "mlp": results["probes"]["mlp"]["summary"],
        "retrieval": results["retrieval"],
    }}, indent=2))


if __name__ == "__main__":
    main()
