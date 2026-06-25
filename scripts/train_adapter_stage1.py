#!/usr/bin/env python3
"""Stage 1: train Qwen-to-Wan conditioning adapter on image generation."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, set_seed
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler

from genmask.adapter import QwenToWanAdapter
from genmask.config import GenMaskConfig
from genmask.dit import GenMaskDiT
from genmask.sampling import sample_timesteps_logit_normal
from genmask.training.config_io import apply_overrides, load_config_file
from genmask.training.dataset import GenerationDataset, collate_fn
from genmask.training.run_dirs import make_timestamped_run_dir
from genmask.vae_utils import encode_image, load_vae
from genmask.vlm_encoder import VLMEncoder


def parse_args():
    parser = argparse.ArgumentParser(description="Train Qwen->Wan adapter on generation flow matching")
    parser.add_argument("--config", type=str, default="configs/stage1_adapter.yaml")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted key=value, e.g. training.max_iterations=200",
    )
    return parser.parse_args()


def build_model_config(cfg_dict: dict) -> GenMaskConfig:
    cfg = GenMaskConfig()
    model = cfg_dict.get("model", {})
    training = cfg_dict.get("training", {})

    for key in [
        "project_root",
        "wan_model_path",
        "vlm_model_path",
        "conditioning_dim",
        "timestep_scale",
    ]:
        if key in model:
            setattr(cfg, key, model[key])

    cfg.image_size = int(training.get("image_size", cfg.image_size))
    cfg.mixed_precision = str(training.get("mixed_precision", cfg.mixed_precision))
    cfg.max_iterations = int(training.get("max_iterations", cfg.max_iterations))
    cfg.learning_rate = float(training.get("learning_rate", cfg.learning_rate))
    cfg.min_learning_rate = float(training.get("min_learning_rate", cfg.min_learning_rate))
    cfg.per_device_batch_size = int(training.get("per_device_batch_size", cfg.per_device_batch_size))
    cfg.gradient_accumulation_steps = int(
        training.get("gradient_accumulation_steps", cfg.gradient_accumulation_steps)
    )
    cfg.output_dir = str(training.get("output_dir", cfg.output_dir))
    return cfg


def preprocess_images(batch, device):
    images = []
    for img in batch["image"]:
        t = TF.to_tensor(img) * 2.0 - 1.0
        images.append(t.unsqueeze(1))
    return torch.stack(images).to(device=device, dtype=torch.bfloat16)


def generation_adapter_loss(dit, vae, adapter, qwen_hidden, image_rgb, timestep_scale):
    with torch.no_grad():
        z_0 = encode_image(vae, image_rgb, normalize=True)

    eps = torch.randn_like(z_0)
    t = sample_timesteps_logit_normal(z_0.shape[0], device=z_0.device)
    t_exp = t[:, None, None, None, None].to(dtype=z_0.dtype)
    z_t = t_exp * eps + (1.0 - t_exp) * z_0
    # Match Wan's native flow convention: model_t tracks noise level sigma,
    # so dz_sigma/dsigma = eps - z_0.
    v_target = eps - z_0

    cond = adapter(qwen_hidden)
    model_t = t * timestep_scale
    v_pred = dit(z_t, model_t, cond, vae_latent=None)
    loss = F.mse_loss(v_pred, v_target)

    with torch.no_grad():
        pred_f = v_pred.float().flatten(1)
        tgt_f = v_target.float().flatten(1)
        cosine = F.cosine_similarity(pred_f, tgt_f, dim=1).mean()
        norm_ratio = (pred_f.norm(dim=1) / tgt_f.norm(dim=1).clamp_min(1e-6)).mean()

    return loss, cosine.detach(), norm_ratio.detach()


def save_checkpoint(accelerator, adapter, optimizer, scheduler, global_step, output_dir):
    if not accelerator.is_main_process:
        return
    os.makedirs(output_dir, exist_ok=True)
    unwrapped = accelerator.unwrap_model(adapter)
    path = os.path.join(output_dir, f"adapter-{global_step}.pt")
    torch.save(
        {
            "global_step": global_step,
            "adapter_state_dict": unwrapped.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )
    print(f"Adapter checkpoint saved to {path}")


def main():
    args = parse_args()
    cfg_dict = apply_overrides(load_config_file(args.config), args.override)
    cfg = build_model_config(cfg_dict)

    training = cfg_dict.get("training", {})
    data = cfg_dict.get("data", {})
    adapter_cfg = cfg_dict.get("adapter", {})

    accelerator = Accelerator(
        mixed_precision=cfg.mixed_precision,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
    )
    set_seed(int(training.get("seed", 42)))
    device = accelerator.device
    is_main = accelerator.is_main_process
    if is_main:
        run_dir = make_timestamped_run_dir(str(training.get("output_dir", cfg.output_dir)), prefix="stage1")
    else:
        run_dir = None
    run_dir = broadcast_object_list([run_dir], from_process=0)[0]
    cfg.output_dir = run_dir

    if is_main:
        print("=" * 60)
        print("Stage 1 adapter training: Qwen text -> Wan generation conditioning")
        print(f"Config: {args.config}")
        print(f"Run dir: {cfg.output_dir}")
        print(f"GPUs: {accelerator.num_processes}")
        print(f"Image size: {cfg.image_size}")
        print(f"Conditioning dim: {cfg.conditioning_dim}")
        print(
            "Effective batch: "
            f"{cfg.per_device_batch_size} x {accelerator.num_processes} x "
            f"{cfg.gradient_accumulation_steps} = "
            f"{cfg.per_device_batch_size * accelerator.num_processes * cfg.gradient_accumulation_steps}"
        )
        print("=" * 60)

    if is_main:
        print("Loading frozen VAE...")
    vae = load_vae(cfg.wan_model_path, device=str(device))

    if is_main:
        print("Loading frozen Qwen2.5-VL...")
    vlm = VLMEncoder(cfg.vlm_model_path, device_map={"": accelerator.local_process_index})

    if is_main:
        print("Loading frozen Wan DiT...")
    dit = GenMaskDiT(cfg)
    dit.load_pretrained_wan(os.path.join(cfg.wan_model_path, "diffusion_pytorch_model.safetensors"))
    dit = dit.to(device=device, dtype=torch.bfloat16)
    dit.eval()
    for p in dit.parameters():
        p.requires_grad = False

    adapter = QwenToWanAdapter(
        in_dim=int(adapter_cfg.get("in_dim", cfg.vlm_hidden_size)),
        out_dim=int(adapter_cfg.get("out_dim", cfg.dit_text_dim)),
        hidden_dim=adapter_cfg.get("hidden_dim"),
    ).to(device)

    optimizer = AdamW(
        adapter.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    dataset = GenerationDataset(
        data_root=str(data.get("data_root", "data/coco")),
        split=str(data.get("split", "train")),
        image_size=cfg.image_size,
        max_samples=data.get("max_samples"),
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=accelerator.num_processes,
        rank=accelerator.local_process_index,
        shuffle=True,
    ) if accelerator.num_processes > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=cfg.per_device_batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=int(data.get("num_workers", 2)),
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    # Keep the scheduler outside accelerator.prepare; prepared schedulers can
    # be stepped once per process, which over-advances cosine decay on DDP.
    adapter, optimizer, loader = accelerator.prepare(adapter, optimizer, loader)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.max_iterations,
        eta_min=cfg.min_learning_rate,
    )

    global_step = 0
    resume = training.get("resume")
    if resume:
        ckpt = torch.load(resume, map_location="cpu")
        accelerator.unwrap_model(adapter).load_state_dict(ckpt["adapter_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        global_step = int(ckpt["global_step"])
        if is_main:
            print(f"Resumed adapter checkpoint {resume} at step {global_step}")

    log_every = int(training.get("log_every", 10))
    save_every = int(training.get("save_every", 1000))
    output_dir = cfg.output_dir
    running_loss = 0.0
    running_cos = 0.0
    running_norm = 0.0
    data_iter = iter(loader)

    optimizer.zero_grad()
    while global_step < cfg.max_iterations:
        for accum_idx in range(cfg.gradient_accumulation_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                if sampler is not None:
                    sampler.set_epoch(global_step)
                data_iter = iter(loader)
                batch = next(data_iter)

            image_rgb = preprocess_images(batch, device)
            captions = batch["target"]
            with torch.no_grad():
                qwen_hidden = vlm.encode_text(captions).to(device=device)

            with accelerator.autocast():
                loss, cosine, norm_ratio = generation_adapter_loss(
                    dit, vae, adapter, qwen_hidden, image_rgb, cfg.timestep_scale
                )
            # Accelerator.backward already applies accumulation loss scaling.
            accelerator.backward(loss)

            running_loss += float(loss.detach())
            running_cos += float(cosine)
            running_norm += float(norm_ratio)

        accelerator.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        global_step += 1

        if global_step % log_every == 0:
            denom = log_every * cfg.gradient_accumulation_steps
            if is_main:
                print(
                    f"Step {global_step}/{cfg.max_iterations} | "
                    f"Loss: {running_loss / denom:.6f} | "
                    f"Cos: {running_cos / denom:.4f} | "
                    f"NormRatio: {running_norm / denom:.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )
            running_loss = 0.0
            running_cos = 0.0
            running_norm = 0.0

        if global_step % save_every == 0:
            save_checkpoint(accelerator, adapter, optimizer, scheduler, global_step, output_dir)

    save_checkpoint(accelerator, adapter, optimizer, scheduler, global_step, output_dir)
    if is_main:
        print("Stage 1 adapter training complete.")


if __name__ == "__main__":
    main()
