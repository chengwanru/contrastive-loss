from __future__ import annotations

"""Inspect Wan transformer blocks and infer feat_dim for configs/default.yaml."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", type=str, default="Wan-AI/Wan2.2-TI2V-5B")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    args = p.parse_args()

    import torch
    from clwm.backbone import list_transformer_blocks, try_load_wan_transformer
    from clwm.wan_train import infer_hidden_dim, unwrap_model

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    bundle = try_load_wan_transformer(args.pretrained, torch_dtype=dtype)
    transformer = bundle["transformer"]
    blocks = list_transformer_blocks(transformer)
    info = {
        "pretrained": args.pretrained,
        "feat_dim": infer_hidden_dim(unwrap_model(transformer)),
        "n_blocks": len(blocks),
        "blocks_head": blocks[:5],
        "blocks_tail": blocks[-5:],
        "suggested_f_wm_block_index": -3 if len(blocks) >= 3 else 0,
        "note": "Set configs/default.yaml model.feat_dim and f_wm.block_index, then lock them.",
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
