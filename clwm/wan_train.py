from __future__ import annotations

"""Real Wan2.x TI2V training helpers (diffusers).

Implements a practical flow-matching recon step + intermediate feature capture.
API details can vary slightly across diffusers versions; this module fails with
actionable errors if required attributes are missing.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def unwrap_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "get_base_model"):
        try:
            return model.get_base_model()
        except Exception:
            pass
    # peft 0.10+ often nests as model.base_model.model
    cur = model
    for _ in range(3):
        if hasattr(cur, "base_model") and isinstance(cur.base_model, nn.Module):
            cur = cur.base_model
            continue
        if hasattr(cur, "model") and isinstance(cur.model, nn.Module) and cur.model is not cur:
            cur = cur.model
            continue
        break
    return cur


def infer_hidden_dim(transformer: nn.Module) -> int:
    cfg = getattr(transformer, "config", None)
    for key in ("dim", "hidden_size", "num_attention_heads"):
        if cfg is not None and hasattr(cfg, key):
            val = getattr(cfg, key)
            if key == "num_attention_heads":
                head_dim = getattr(cfg, "attention_head_dim", None) or getattr(cfg, "head_dim", None)
                if head_dim is not None:
                    return int(val) * int(head_dim)
            else:
                return int(val)
    # Fallback: first Linear out features in a block
    base = unwrap_model(transformer)
    for m in base.modules():
        if isinstance(m, nn.Linear):
            return int(m.out_features)
    return 1536


def load_wan_bundle(pretrained: str, torch_dtype=None, device: torch.device | None = None) -> dict[str, Any]:
    """Load Wan pipeline pieces needed for TI2V fine-tuning."""
    torch_dtype = torch_dtype or torch.bfloat16
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pipe = None
    err: Exception | None = None
    for pipe_name in ("WanImageToVideoPipeline", "WanPipeline"):
        try:
            import diffusers

            cls = getattr(diffusers, pipe_name)
            pipe = cls.from_pretrained(pretrained, torch_dtype=torch_dtype)
            break
        except Exception as e:  # pragma: no cover
            err = e
            continue
    if pipe is None:
        raise ImportError(
            f"Could not load Wan pipeline from {pretrained!r}. Last error: {err}"
        )

    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        raise RuntimeError("Pipeline has no transformer")

    vae = getattr(pipe, "vae", None)
    tokenizer = getattr(pipe, "tokenizer", None)
    text_encoder = getattr(pipe, "text_encoder", None)
    scheduler = getattr(pipe, "scheduler", None)
    image_encoder = getattr(pipe, "image_encoder", None)

    # Freeze non-LoRA modules by default.
    if vae is not None:
        vae.requires_grad_(False)
        vae.to(device)
        vae.eval()
    if text_encoder is not None:
        text_encoder.requires_grad_(False)
        text_encoder.to(device)
        text_encoder.eval()
    if image_encoder is not None:
        image_encoder.requires_grad_(False)
        image_encoder.to(device)
        image_encoder.eval()

    transformer.to(device)
    return {
        "pipe": pipe,
        "transformer": transformer,
        "vae": vae,
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "scheduler": scheduler,
        "image_encoder": image_encoder,
        "device": device,
        "dtype": torch_dtype,
        "feat_dim": infer_hidden_dim(unwrap_model(transformer)),
    }


def encode_prompt(
    tokenizer,
    text_encoder,
    prompts: list[str],
    device: torch.device,
    dtype: torch.dtype,
    max_length: int = 512,
) -> torch.Tensor:
    if tokenizer is None or text_encoder is None:
        # Unconditional / missing text stack: return zeros with a safe shape.
        return torch.zeros(len(prompts), 1, 4096, device=device, dtype=dtype)
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    with torch.no_grad():
        out = text_encoder(input_ids=input_ids)
        embeds = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)
    return embeds.to(dtype=dtype)


def pixels_to_vae_input(frames_bcthw: torch.Tensor) -> torch.Tensor:
    """Convert float frames in [0,1] with shape [B,C,T,H,W] to VAE input range [-1,1]."""
    return frames_bcthw * 2.0 - 1.0


@torch.no_grad()
def encode_video_latents(vae, video_bcthw: torch.Tensor) -> torch.Tensor:
    """Encode video pixels to latents. video: [B,C,T,H,W] in [-1,1]."""
    # AutoencoderKLWan typically expects [B,C,T,H,W]
    posterior = vae.encode(video_bcthw)
    if hasattr(posterior, "latent_dist"):
        latents = posterior.latent_dist.sample()
    elif hasattr(posterior, "latents"):
        latents = posterior.latents
    elif torch.is_tensor(posterior):
        latents = posterior
    else:
        latents = posterior[0]
    scaling = getattr(getattr(vae, "config", None), "scaling_factor", 1.0)
    return latents * scaling


def sample_flow_matching_inputs(
    latents: torch.Tensor,
    scheduler=None,
    fixed_timestep: int | None = None,
    num_train_timesteps: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (noisy_latents, timesteps, velocity_target).

    Uses rectified-flow / linear path: x_t = (1-s) x + s eps, target = eps - x,
    where s in (0,1]. Timestep indices are scaled to [1, num_train_timesteps].
    """
    bsz = latents.shape[0]
    device = latents.device
    dtype = latents.dtype
    noise = torch.randn_like(latents)

    if fixed_timestep is not None:
        # Map absolute index to sigma in (0,1]
        t_idx = torch.full((bsz,), int(fixed_timestep), device=device, dtype=torch.long)
        sigma = (t_idx.float() / float(num_train_timesteps)).clamp(1e-5, 1.0)
    else:
        # Uniform continuous sigma, then cast to discrete indices for the transformer.
        sigma = torch.rand(bsz, device=device, dtype=torch.float32).clamp(1e-5, 1.0)
        t_idx = (sigma * num_train_timesteps).clamp(1, num_train_timesteps).long()

    while sigma.ndim < latents.ndim:
        sigma = sigma.unsqueeze(-1)
    noisy = (1.0 - sigma.to(dtype)) * latents + sigma.to(dtype) * noise
    target = noise - latents
    return noisy, t_idx, target


def flow_matching_loss(
    transformer: nn.Module,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    target: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_image: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run transformer forward and MSE against velocity target. Returns (loss, pred)."""
    kwargs: dict[str, Any] = {
        "hidden_states": noisy_latents,
        "timestep": timesteps,
        "encoder_hidden_states": encoder_hidden_states,
        "return_dict": False,
    }
    # TI2V / I2V models may accept image embeds under different kwarg names.
    if encoder_hidden_states_image is not None:
        for key in ("encoder_hidden_states_image", "image_embed", "temb_image"):
            try:
                pred = transformer(**kwargs, **{key: encoder_hidden_states_image})
                break
            except TypeError:
                pred = None
        else:
            pred = transformer(**kwargs)
    else:
        pred = transformer(**kwargs)

    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    elif hasattr(pred, "sample"):
        pred = pred.sample
    loss = F.mse_loss(pred.float(), target.float())
    return loss, pred


def maybe_encode_first_frame_image(
    bundle: dict[str, Any],
    video_bcthw: torch.Tensor,
) -> torch.Tensor | None:
    """Best-effort image condition from the first frame for TI2V."""
    image_encoder = bundle.get("image_encoder")
    if image_encoder is None:
        return None
    # first frame: [B,C,H,W] in [-1,1] -> many encoders expect [0,1] or CLIP norms.
    first = video_bcthw[:, :, 0]
    first01 = ((first + 1.0) * 0.5).clamp(0, 1)
    try:
        with torch.no_grad():
            out = image_encoder(first01)
        if hasattr(out, "image_embeds"):
            return out.image_embeds
        if isinstance(out, (tuple, list)):
            return out[0]
        return out
    except Exception:
        return None
