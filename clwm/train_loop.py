from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from clwm.backbone import FakeWanBackbone, attach_lora, resolve_trainable_params, try_load_wan_transformer
from clwm.losses import ContrastiveLoss, action_mse_loss
from clwm.models import ActionEncoder, ActionHead, FeatureExtractor, ProjectionHead
from clwm.utils import ensure_dir
from clwm.wan_train import (
    encode_prompt,
    encode_video_latents,
    flow_matching_loss,
    maybe_encode_first_frame_image,
    pixels_to_vae_input,
    sample_flow_matching_inputs,
    unwrap_model,
)


GroupName = Literal["baseline", "contrastive", "direct"]


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_pairs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "action": torch.stack([b["action"] for b in batch], dim=0),
        "task_id": [b["task_id"] for b in batch],
        "traj_id": [b["traj_id"] for b in batch],
        "timestep": torch.tensor([b["timestep"] for b in batch], dtype=torch.long),
        "flat_index": [b["flat_index"] for b in batch],
        "path": [b["path"] for b in batch],
    }
    if "neg_actions" in batch[0]:
        out["neg_actions"] = torch.stack([b["neg_actions"] for b in batch], dim=0)
    if "frames" in batch[0] and batch[0]["frames"] is not None:
        out["frames"] = torch.stack([b["frames"] for b in batch], dim=0)  # [B,C,T,H,W]
    return out


class Trainer:
    """Shared training loop for groups A/B/C."""

    def __init__(self, cfg: dict[str, Any], group: GroupName, device: torch.device | None = None) -> None:
        self.cfg = cfg
        self.group = group
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(int(cfg["experiment"]["seed"]))

        out = Path(cfg["experiment"]["output_dir"]) / group
        self.output_dir = ensure_dir(out)
        self.log_path = self.output_dir / "train_log.jsonl"
        self.wan_bundle: dict[str, Any] | None = None

        use_fake = bool(cfg.get("model", {}).get("use_fake_backbone", True))
        if use_fake:
            hidden = int(cfg.get("model", {}).get("feat_dim", 128))
            self.backbone = FakeWanBackbone(hidden_dim=hidden).to(self.device)
            self.feat_dim = hidden
        else:
            dtype_name = str(cfg["train"].get("mixed_precision", "bf16"))
            torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
            self.wan_bundle = try_load_wan_transformer(
                cfg["model"]["pretrained"],
                torch_dtype=torch_dtype,
                device=self.device,
            )
            transformer = self.wan_bundle["transformer"]
            self.backbone = attach_lora(transformer, cfg["model"]["lora"])
            self.backbone.to(self.device)
            self.feat_dim = int(cfg.get("model", {}).get("feat_dim") or self.wan_bundle["feat_dim"])
            self.wan_bundle["transformer"] = self.backbone

        self.feature_extractor = FeatureExtractor(
            self.backbone,
            block_index=int(cfg["f_wm"]["block_index"]),
            pooling=str(cfg["f_wm"]["pooling"]),
        )

        proj_cfg = cfg["projection"]
        self.projection = ProjectionHead(
            in_dim=self.feat_dim,
            out_dim=int(proj_cfg["out_dim"]),
            hidden_dim=int(proj_cfg["hidden_dim"]),
            kind=str(proj_cfg["type"]),
        ).to(self.device)
        self.action_encoder = ActionEncoder(
            action_dim=int(cfg["data"]["action_dim"]),
            hidden_dim=int(cfg["action_encoder"]["hidden_dim"]),
            out_dim=int(cfg["action_encoder"]["out_dim"]),
        ).to(self.device)
        self.action_head = ActionHead(
            in_dim=self.feat_dim,
            action_dim=int(cfg["data"]["action_dim"]),
            hidden_dim=int(cfg["action_head"]["hidden_dim"]),
        ).to(self.device)

        self.contrastive = ContrastiveLoss(
            temperature=float(cfg["contrastive"]["temperature"]),
            use_in_batch=bool(cfg["contrastive"]["use_in_batch_negatives"]),
        )

        params = resolve_trainable_params(self.backbone)
        if group == "contrastive":
            params += list(self.projection.parameters())
            params += list(self.action_encoder.parameters())
        if group == "direct":
            params += list(self.action_head.parameters())
        if group == "baseline":
            params = resolve_trainable_params(self.backbone)

        self.optimizer = torch.optim.AdamW(
            params,
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
        )
        self.lambda_c = float(cfg["contrastive"]["lambda"])
        self.lambda_aux = float(cfg["direct"]["lambda_aux"])
        self.grad_accum = int(cfg["train"]["grad_accum_steps"])
        self.max_steps = int(cfg["train"]["max_steps"])
        self.baseline_recon_ref: dict[int, float] = {}
        self.fixed_noise_t = int(cfg["f_wm"]["noise_timestep"])
        self.prompt_template = str(cfg.get("data", {}).get("prompt_template", "robot manipulation: {task_id}"))

    def _encode_latent_batch(self, batch: dict[str, Any]) -> torch.Tensor:
        bsz = batch["action"].shape[0]
        action = batch["action"].to(self.device)
        tokens = torch.randn(bsz, 16, self.feat_dim, device=self.device)
        d = min(self.feat_dim, action.shape[-1])
        tokens[:, :, :d] = tokens[:, :, :d] + action[:, None, :d] * 0.1
        return tokens

    def _forward_recon_and_feat(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        with self.feature_extractor:
            if isinstance(self.backbone, FakeWanBackbone):
                x = self._encode_latent_batch(batch)
                recon = self.backbone.flow_matching_loss(x)
                _ = self.backbone(x)
            else:
                recon = self._real_wan_recon_loss(batch)
        feat = self.feature_extractor.pop()
        # If hooked activation channel dim != configured feat_dim, project lazily is wrong;
        # instead require config feat_dim match. Soft-check:
        if feat.shape[-1] != self.feat_dim:
            raise RuntimeError(
                f"F^WM dim {feat.shape[-1]} != configured feat_dim {self.feat_dim}. "
                f"Set model.feat_dim to {feat.shape[-1]} after inspect_wan_blocks."
            )
        return recon, feat

    def _real_wan_recon_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        if self.wan_bundle is None:
            raise RuntimeError("Wan bundle not loaded")
        if "frames" not in batch:
            raise KeyError("batch missing `frames` [B,C,T,H,W]; set data.libero_root and load_frames")

        frames = batch["frames"].to(self.device, dtype=self.wan_bundle["dtype"])
        video = pixels_to_vae_input(frames)
        vae = self.wan_bundle["vae"]
        if vae is None:
            raise RuntimeError("Wan VAE missing from pipeline")

        with torch.no_grad():
            latents = encode_video_latents(vae, video)

        # Aux losses / probing use the locked noise timestep so F^WM is comparable.
        noisy, timesteps, target = sample_flow_matching_inputs(
            latents,
            scheduler=self.wan_bundle.get("scheduler"),
            fixed_timestep=self.fixed_noise_t,
            num_train_timesteps=int(
                getattr(getattr(self.wan_bundle.get("scheduler"), "config", None), "num_train_timesteps", 1000)
            ),
        )

        prompts = [self.prompt_template.format(task_id=t) for t in batch["task_id"]]
        encoder_hidden_states = encode_prompt(
            self.wan_bundle.get("tokenizer"),
            self.wan_bundle.get("text_encoder"),
            prompts,
            device=self.device,
            dtype=self.wan_bundle["dtype"],
        )
        image_emb = maybe_encode_first_frame_image(self.wan_bundle, video)

        loss, _pred = flow_matching_loss(
            self.backbone,
            noisy_latents=noisy,
            timesteps=timesteps,
            target=target,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_image=image_emb,
        )
        return loss

    def training_step(self, batch: dict[str, Any]) -> dict[str, float]:
        self.backbone.train()
        recon, feat = self._forward_recon_and_feat(batch)
        loss = recon
        logs = {"loss_recon": float(recon.detach().cpu())}

        if self.group == "contrastive":
            anchor = self.projection(feat)
            positive = self.action_encoder(batch["action"].to(self.device))
            neg = batch.get("neg_actions")
            neg_emb = None
            if neg is not None and neg.numel() > 0:
                b, k, d = neg.shape
                neg_emb = self.action_encoder(neg.to(self.device).reshape(b * k, d)).reshape(b, k, -1)
            c_loss = self.contrastive(anchor, positive, negatives=neg_emb)
            loss = loss + self.lambda_c * c_loss
            logs["loss_contrast"] = float(c_loss.detach().cpu())

        if self.group == "direct":
            pred = self.action_head(feat)
            a_loss = action_mse_loss(pred, batch["action"].to(self.device))
            loss = loss + self.lambda_aux * a_loss
            logs["loss_action_mse"] = float(a_loss.detach().cpu())

        logs["loss_total"] = float(loss.detach().cpu())
        loss = loss / self.grad_accum
        loss.backward()
        return logs

    def save_ckpt(self, step: int) -> Path:
        path = self.output_dir / f"ckpt_step{step}.pt"
        payload = {
            "step": step,
            "group": self.group,
            "cfg_f_wm": self.cfg["f_wm"],
            "backbone": self.backbone.state_dict(),
            "projection": self.projection.state_dict(),
            "action_encoder": self.action_encoder.state_dict(),
            "action_head": self.action_head.state_dict(),
            "feat_dim": self.feat_dim,
            "optimizer": self.optimizer.state_dict(),
            "use_fake_backbone": isinstance(self.backbone, FakeWanBackbone),
        }
        torch.save(payload, path)
        return path

    def fit(self, train_loader: DataLoader, baseline_log: Path | None = None) -> None:
        if baseline_log and baseline_log.exists() and self.group != "baseline":
            self.baseline_recon_ref = _load_recon_curve(baseline_log)

        step = 0
        self.optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        while step < self.max_steps:
            for batch in train_loader:
                logs = self.training_step(batch)
                if (step + 1) % self.grad_accum == 0:
                    nn.utils.clip_grad_norm_(
                        [p for p in self.backbone.parameters() if p.requires_grad],
                        float(self.cfg["train"]["max_grad_norm"]),
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                step += 1
                if step % int(self.cfg["train"]["log_every"]) == 0:
                    logs["step"] = step
                    logs["secs"] = time.time() - t0
                    self._append_log(logs)
                    print(json.dumps(logs), flush=True)

                if step in self.baseline_recon_ref and self.group != "baseline":
                    ref = self.baseline_recon_ref[step]
                    cur = logs.get("loss_recon")
                    if cur is not None and ref > 0:
                        degrade = (cur - ref) / ref
                        if degrade > float(self.cfg["train"]["recon_degrade_warn"]):
                            warn = {
                                "step": step,
                                "warning": "recon_degraded",
                                "degrade": degrade,
                                "ref": ref,
                                "cur": cur,
                            }
                            self._append_log(warn)
                            print(json.dumps(warn), flush=True)

                if step % int(self.cfg["train"]["ckpt_every"]) == 0:
                    self.save_ckpt(step)
                if step >= self.max_steps:
                    break
        self.save_ckpt(step)

    def _append_log(self, row: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def _load_recon_curve(path: Path) -> dict[int, float]:
    curve: dict[int, float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "step" in row and "loss_recon" in row:
            curve[int(row["step"])] = float(row["loss_recon"])
    return curve
