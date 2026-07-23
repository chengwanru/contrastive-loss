from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from clwm.backbone import FakeWanBackbone, attach_lora, try_load_wan_transformer
from clwm.losses import dimensional_mse, r2_score
from clwm.models import FeatureExtractor, LinearProbe, MLPProbe
from clwm.train_loop import collate_pairs, set_seed
from clwm.utils import ensure_dir
from clwm.wan_train import (
    encode_prompt,
    encode_video_latents,
    flow_matching_loss,
    maybe_encode_first_frame_image,
    pixels_to_vae_input,
    sample_flow_matching_inputs,
)


ProbeKind = Literal["linear", "mlp"]


@torch.no_grad()
def extract_features_fake(
    backbone: nn.Module,
    loader: DataLoader,
    cfg: dict[str, Any],
    feat_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    extractor = FeatureExtractor(
        backbone,
        block_index=int(cfg["f_wm"]["block_index"]),
        pooling=str(cfg["f_wm"]["pooling"]),
    )
    feats, actions = [], []
    backbone.eval()
    for batch in loader:
        action = batch["action"].to(device)
        x = torch.randn(action.shape[0], 16, feat_dim, device=device)
        d = min(feat_dim, action.shape[-1])
        x[:, :, :d] = x[:, :, :d] + action[:, None, :d] * 0.1
        with extractor:
            _ = backbone(x)
        feats.append(extractor.pop().cpu())
        actions.append(batch["action"].cpu())
    return torch.cat(feats, dim=0), torch.cat(actions, dim=0)


@torch.no_grad()
def extract_features_wan(
    backbone: nn.Module,
    wan_bundle: dict[str, Any],
    loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    extractor = FeatureExtractor(
        backbone,
        block_index=int(cfg["f_wm"]["block_index"]),
        pooling=str(cfg["f_wm"]["pooling"]),
    )
    feats, actions = [], []
    backbone.eval()
    prompt_template = str(cfg.get("data", {}).get("prompt_template", "robot manipulation: {task_id}"))
    fixed_t = int(cfg["f_wm"]["noise_timestep"])
    num_train_timesteps = int(
        getattr(getattr(wan_bundle.get("scheduler"), "config", None), "num_train_timesteps", 1000)
    )
    for batch in loader:
        if "frames" not in batch:
            raise KeyError("held_out batch missing frames for Wan feature extraction")
        frames = batch["frames"].to(device, dtype=wan_bundle["dtype"])
        video = pixels_to_vae_input(frames)
        latents = encode_video_latents(wan_bundle["vae"], video)
        noisy, timesteps, target = sample_flow_matching_inputs(
            latents,
            scheduler=wan_bundle.get("scheduler"),
            fixed_timestep=fixed_t,
            num_train_timesteps=num_train_timesteps,
        )
        prompts = [prompt_template.format(task_id=t) for t in batch["task_id"]]
        enc = encode_prompt(
            wan_bundle.get("tokenizer"),
            wan_bundle.get("text_encoder"),
            prompts,
            device=device,
            dtype=wan_bundle["dtype"],
        )
        image_emb = maybe_encode_first_frame_image(wan_bundle, video)
        with extractor:
            _loss, _pred = flow_matching_loss(
                backbone,
                noisy_latents=noisy,
                timesteps=timesteps,
                target=target,
                encoder_hidden_states=enc,
                encoder_hidden_states_image=image_emb,
            )
        feats.append(extractor.pop().float().cpu())
        actions.append(batch["action"].cpu())
    return torch.cat(feats, dim=0), torch.cat(actions, dim=0)


def train_probe(
    kind: ProbeKind,
    feats_train: torch.Tensor,
    acts_train: torch.Tensor,
    feats_val: torch.Tensor,
    acts_val: torch.Tensor,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, float]]:
    set_seed(seed)
    in_dim = feats_train.shape[-1]
    action_dim = acts_train.shape[-1]
    if kind == "linear":
        probe: nn.Module = LinearProbe(in_dim, action_dim)
    else:
        probe = MLPProbe(in_dim, action_dim, hidden_dim=int(cfg["probe"]["mlp_hidden_dim"]))
    probe = probe.to(device)
    opt = torch.optim.AdamW(
        probe.parameters(),
        lr=float(cfg["probe"]["lr"]),
        weight_decay=float(cfg["probe"]["weight_decay"]),
    )
    bs = int(cfg["probe"]["batch_size"])
    patience = int(cfg["probe"]["early_stop_patience"])
    max_epochs = int(cfg["probe"]["max_epochs"])

    best_state = None
    best_val = float("inf")
    bad = 0
    n = feats_train.shape[0]

    for _epoch in range(max_epochs):
        probe.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            pred = probe(feats_train[idx].to(device))
            loss = nn.functional.mse_loss(pred, acts_train[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        probe.eval()
        with torch.no_grad():
            val_pred = probe(feats_val.to(device))
            val_loss = nn.functional.mse_loss(val_pred, acts_val.to(device)).item()
        if val_loss + 1e-8 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        probe.load_state_dict(best_state)
    return probe, {"best_val_mse": best_val}


@torch.no_grad()
def evaluate_probe(probe: nn.Module, feats: torch.Tensor, acts: torch.Tensor, device: torch.device) -> dict[str, float]:
    probe.eval()
    pred = probe(feats.to(device)).cpu()
    metrics = dimensional_mse(pred, acts)
    out = {k: float(v) for k, v in metrics.items()}
    out["r2_all"] = float(r2_score(pred, acts))
    out["r2_pos"] = float(r2_score(pred[:, 0:3], acts[:, 0:3]))
    out["r2_rot"] = float(r2_score(pred[:, 3:6], acts[:, 3:6]))
    out["r2_gripper"] = float(r2_score(pred[:, 6:7], acts[:, 6:7]))
    return out


@torch.no_grad()
def retrieval_metrics(
    feats: torch.Tensor,
    acts: torch.Tensor,
    ks: list[int],
    gallery_size: int,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = feats.shape[0]
    g = min(gallery_size, n)
    idx = rng.choice(n, size=g, replace=False)
    f = feats[idx].numpy()
    a = acts[idx].numpy()
    a_aug = np.concatenate([a, np.ones((g, 1), dtype=np.float32)], axis=1)
    w, *_ = np.linalg.lstsq(a_aug, f, rcond=None)
    a_emb = a_aug @ w
    f_n = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    a_n = a_emb / (np.linalg.norm(a_emb, axis=1, keepdims=True) + 1e-8)
    sims = f_n @ a_n.T
    order = np.argsort(-sims, axis=1)
    out: dict[str, float] = {}
    for k in ks:
        hits = sum(1 for i in range(g) if i in order[i, :k])
        out[f"retrieval@{k}"] = hits / g
    return out


def run_eval_for_ckpt(
    cfg: dict[str, Any],
    ckpt_path: Path,
    datasets: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_dim = int(ckpt.get("feat_dim", 128))
    use_fake = bool(ckpt.get("use_fake_backbone", cfg.get("model", {}).get("use_fake_backbone", True)))

    loaders = {
        name: DataLoader(
            datasets[name],
            batch_size=min(int(cfg["probe"]["batch_size"]), 8) if not use_fake else int(cfg["probe"]["batch_size"]),
            shuffle=False,
            collate_fn=collate_pairs,
        )
        for name in ("train", "probe_val", "held_out")
    }

    wan_bundle = None
    if use_fake:
        backbone: nn.Module = FakeWanBackbone(hidden_dim=feat_dim).to(device)
        backbone.load_state_dict(ckpt["backbone"])
        extract_fn = lambda loader: extract_features_fake(backbone, loader, cfg, feat_dim, device)
    else:
        dtype_name = str(cfg["train"].get("mixed_precision", "bf16"))
        torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
        wan_bundle = try_load_wan_transformer(cfg["model"]["pretrained"], torch_dtype=torch_dtype, device=device)
        backbone = attach_lora(wan_bundle["transformer"], cfg["model"]["lora"]).to(device)
        backbone.load_state_dict(ckpt["backbone"], strict=False)
        wan_bundle["transformer"] = backbone
        extract_fn = lambda loader: extract_features_wan(backbone, wan_bundle, loader, cfg, device)

    feats = {}
    acts = {}
    for name, loader in loaders.items():
        f, a = extract_fn(loader)
        feats[name], acts[name] = f, a

    results: dict[str, Any] = {"ckpt": str(ckpt_path), "group": ckpt.get("group"), "probes": {}}
    for kind in ("linear", "mlp"):
        seed_rows = []
        for seed in cfg["probe"]["seeds"]:
            probe, aux = train_probe(
                kind,  # type: ignore[arg-type]
                feats["train"],
                acts["train"],
                feats["probe_val"],
                acts["probe_val"],
                cfg,
                int(seed),
                device,
            )
            metrics = evaluate_probe(probe, feats["held_out"], acts["held_out"], device)
            metrics.update(aux)
            metrics["seed"] = int(seed)
            seed_rows.append(metrics)
        results["probes"][kind] = {"runs": seed_rows, "summary": _mean_std(seed_rows)}

    results["retrieval"] = retrieval_metrics(
        feats["held_out"],
        acts["held_out"],
        ks=list(cfg["eval"]["retrieval_ks"]),
        gallery_size=int(cfg["eval"]["gallery_size"]),
        seed=int(cfg["experiment"]["seed"]),
    )
    return results


def _mean_std(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = [k for k in rows[0].keys() if k != "seed"]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
    return out


def save_results(path: Path, results: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
