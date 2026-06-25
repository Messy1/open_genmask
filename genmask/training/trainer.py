"""Training loop for GenMask segmentation (single-GPU and multi-GPU)."""

import os
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from accelerate import Accelerator
from accelerate.utils import set_seed
from typing import Optional
import torchvision.transforms.functional as TF

from genmask.config import GenMaskConfig
from genmask.adapter import QwenToWanAdapter
from genmask.dit import GenMaskDiT
from genmask.vae_utils import load_vae
from genmask.vlm_encoder import VLMEncoder
from genmask.training.loss import flow_matching_loss, generation_loss
from genmask.training.targets import (
    SEGMENTATION_TARGET_TYPES,
    build_segmentation_target,
)


class GenMaskTrainer:
    """Trainer for GenMask segmentation model (supports accelerate multi-GPU)."""

    def __init__(self, config: GenMaskConfig):
        self.cfg = config
        if config.seg_target_type not in SEGMENTATION_TARGET_TYPES:
            raise ValueError(
                f"Unsupported seg_target_type={config.seg_target_type!r}; "
                f"expected one of {SEGMENTATION_TARGET_TYPES}"
            )
        if (
            not config.adapter_path
            and config.conditioning_dim != config.vlm_hidden_size
        ):
            raise ValueError(
                "adapter_path is required when conditioning_dim "
                f"({config.conditioning_dim}) differs from the Qwen hidden "
                f"size ({config.vlm_hidden_size}). Train Stage 1 first, then "
                "set model.adapter_path or pass "
                "--override model.adapter_path=/path/to/adapter.pt."
            )

        # ---- Accelerator ----
        self.accelerator = Accelerator(
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=None,
        )
        set_seed(42, device_specific=True)
        self.device = self.accelerator.device
        self.is_main = self.accelerator.is_main_process

        # ---- Build models ----
        if self.is_main:
            print("=" * 50)
            print(f"Building GenMask models on {self.accelerator.num_processes} GPUs...")

        # VAE (frozen, small: replicate per process)
        if self.is_main:
            print("Loading VAE...")
        self.vae = load_vae(config.wan_model_path, device=str(self.device))

        # VLM (frozen, large: each process pins to its own GPU)
        if self.is_main:
            print("Loading VLM...")
        self.vlm = VLMEncoder(
            config.vlm_model_path,
            device_map={"": self.accelerator.local_process_index},
        )

        self.adapter = None
        if config.adapter_path:
            if self.is_main:
                print(f"Loading frozen Qwen->Wan adapter: {config.adapter_path}")
            self.adapter = QwenToWanAdapter(
                in_dim=config.vlm_hidden_size,
                out_dim=config.dit_text_dim,
                hidden_dim=config.adapter_hidden_dim,
            ).to(self.device)
            ckpt = torch.load(config.adapter_path, map_location="cpu")
            state = ckpt.get("adapter_state_dict", ckpt)
            self.adapter.load_state_dict(state, strict=True)
            self.adapter.eval().requires_grad_(False)

        # DiT (trainable, DDP via accelerate)
        if self.is_main:
            print("Loading DiT...")
        self.dit = GenMaskDiT(config)
        self.dit.load_pretrained_wan(
            os.path.join(config.wan_model_path, "diffusion_pytorch_model.safetensors")
        )

        # ---- Optimizer ----
        self.optimizer = AdamW(
            self.dit.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

        # ---- Prepare with accelerate (wraps DiT + optimizer with DDP) ----
        # Keep the scheduler outside accelerator.prepare; Accelerate may step
        # prepared schedulers once per process, which makes cosine decay run
        # too fast in multi-GPU training.
        self.dit, self.optimizer = self.accelerator.prepare(
            self.dit, self.optimizer
        )

        # ---- LR Scheduler ----
        if config.scheduler_type == "constant":
            self.scheduler = LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)
        elif config.scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config.max_iterations,
                eta_min=config.min_learning_rate,
            )
        else:
            raise ValueError(f"Unsupported scheduler_type: {config.scheduler_type}")

        # ---- Counters ----
        self.global_step = 0

        if self.is_main:
            total = sum(p.numel() for p in self.dit.parameters()) / 1e9
            trainable = sum(p.numel() for p in self.dit.parameters() if p.requires_grad) / 1e9
            print(f"DiT: {total:.2f}B total, {trainable:.2f}B trainable")
            if self.adapter is not None:
                adapter_params = sum(p.numel() for p in self.adapter.parameters()) / 1e6
                print(f"Adapter: {adapter_params:.2f}M frozen, Qwen hidden -> {config.dit_text_dim}")
            print(f"Scheduler: {config.scheduler_type}, lr={config.learning_rate}, min_lr={config.min_learning_rate}")
            print(f"Effective batch: {config.per_device_batch_size} × "
                  f"{self.accelerator.num_processes} GPUs × "
                  f"{config.gradient_accumulation_steps} accum = "
                  f"{config.per_device_batch_size * self.accelerator.num_processes * config.gradient_accumulation_steps}")

    def preprocess_batch(self, batch):
        """Convert PIL images to tensors for VAE."""
        images_pil = batch["image"]

        images_vae = []
        for img in images_pil:
            t = TF.to_tensor(img) * 2.0 - 1.0
            t = t.unsqueeze(1)
            images_vae.append(t)
        images_vae = torch.stack(images_vae).to(
            device=self.device, dtype=torch.bfloat16
        )

        masks = []
        for mask_pil in batch["mask"]:
            t = TF.to_tensor(mask_pil)
            t = t.unsqueeze(1)
            masks.append(t)
        masks = torch.stack(masks).to(
            device=self.device, dtype=torch.bfloat16
        )
        segmentation_target = build_segmentation_target(
            images_vae,
            masks,
            self.cfg.seg_target_type,
        )

        return images_pil, images_vae, segmentation_target

    def preprocess_gen_batch(self, batch):
        """Convert generation batch images to tensors."""
        images_pil = batch["image"]
        images_vae = []
        for img in images_pil:
            t = TF.to_tensor(img) * 2.0 - 1.0
            t = t.unsqueeze(1)
            images_vae.append(t)
        images_vae = torch.stack(images_vae).to(
            device=self.device, dtype=torch.bfloat16
        )
        return images_pil, images_vae

    @torch.no_grad()
    def encode_condition(self, images_pil, targets, text_only: bool):
        """Encode Qwen condition and optionally project to Wan T5 dimension."""
        if text_only:
            hidden = self.vlm.encode_text(targets)
        else:
            hidden = self.vlm.encode(images_pil, targets)

        if self.adapter is None:
            return hidden.to(device=self.device)

        dtype = next(self.adapter.parameters()).dtype
        hidden = hidden.to(device=self.device, dtype=dtype)
        return self.adapter(hidden)

    def train_step(self, batch) -> float:
        """Single training step — dispatches to seg or gen loss."""
        is_generation = "task" in batch and batch["task"][0] == "generation"

        if is_generation:
            images_pil, images_vae = self.preprocess_gen_batch(batch)
            targets = batch["target"]
            vlm_hidden = self.encode_condition(images_pil, targets, text_only=True)
            with self.accelerator.autocast():
                loss = generation_loss(
                    self.dit, self.vae, vlm_hidden, images_vae,
                    timestep_scale=self.cfg.timestep_scale,
                )
        else:
            images_pil, images_vae, segmentation_target = self.preprocess_batch(
                batch
            )
            targets = batch["target"]
            vlm_hidden = self.encode_condition(images_pil, targets, text_only=False)
            with self.accelerator.autocast():
                loss = flow_matching_loss(
                    self.dit, self.vae, vlm_hidden,
                    segmentation_target, images_vae,
                    a=self.cfg.seg_a,
                    timestep_scale=self.cfg.timestep_scale,
                    vae_injection=self.cfg.vae_injection,
                )

        # Accelerator.backward applies the 1 / gradient_accumulation_steps
        # scaling configured in Accelerator. Dividing here again would scale
        # accumulated gradients by 1 / accumulation_steps twice.
        self.accelerator.backward(loss)
        return loss.item()

    def optimizer_step(self):
        """Step optimizer with gradient clipping."""
        self.accelerator.clip_grad_norm_(self.dit.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        self.global_step += 1

    def save_checkpoint(self, path: Optional[str] = None):
        """Save DiT checkpoint (main process only)."""
        if not self.accelerator.is_main_process:
            return
        if path is None:
            path = os.path.join(self.cfg.output_dir, f"checkpoint-{self.global_step}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Unwrap DDP to get raw model
        unwrapped = self.accelerator.unwrap_model(self.dit)
        torch.save(
            {
                "global_step": self.global_step,
                "model_state_dict": unwrapped.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
            },
            path,
        )
        print(f"Checkpoint saved to {path}")
        self._prune_checkpoints(os.path.dirname(path))

    def _prune_checkpoints(self, directory: str):
        """Keep only the latest numbered checkpoints in the current run dir."""
        max_keep = int(getattr(self.cfg, "max_checkpoints", 0) or 0)
        if max_keep <= 0:
            return

        numbered = []
        pattern = re.compile(r"^checkpoint-(\d+)\.pt$")
        for name in os.listdir(directory):
            match = pattern.match(name)
            if match:
                numbered.append((int(match.group(1)), os.path.join(directory, name)))

        numbered.sort()
        for _, old_path in numbered[:-max_keep]:
            try:
                os.remove(old_path)
                print(f"Pruned old checkpoint: {old_path}")
            except OSError as exc:
                print(f"Warning: failed to prune checkpoint {old_path}: {exc}")

    def load_checkpoint(self, path: str, reset_scheduler: bool = False):
        """Load DiT checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        unwrapped = self.accelerator.unwrap_model(self.dit)
        unwrapped.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        self.global_step = ckpt["global_step"]
        if not reset_scheduler:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if self.is_main:
                current_lr = self.scheduler.get_last_lr()[0]
                print(
                    f"Restored scheduler state at step {self.global_step}: "
                    f"LR={current_lr:.2e}"
                )
                print(f"Checkpoint loaded from {path} (step {self.global_step})")
            return

        for group in self.optimizer.param_groups:
            group["lr"] = self.cfg.learning_rate
            group["initial_lr"] = self.cfg.learning_rate

        if self.cfg.scheduler_type == "constant":
            self.scheduler = LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)
            if self.is_main:
                print(
                    f"Reset scheduler at step {self.global_step}: "
                    f"constant LR={self.cfg.learning_rate:.2e}"
                )
        elif self.cfg.scheduler_type == "cosine":
            remaining_steps = max(
                1, self.cfg.max_iterations - self.global_step
            )
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.cfg.min_learning_rate,
            )
            if self.is_main:
                print(
                    f"Reset scheduler at step {self.global_step}: cosine "
                    f"{self.cfg.learning_rate:.2e} -> "
                    f"{self.cfg.min_learning_rate:.2e} over "
                    f"{remaining_steps} remaining steps"
                )
        else:
            raise ValueError(
                f"Unsupported scheduler_type: {self.cfg.scheduler_type}"
            )

        if self.is_main:
            print(f"Checkpoint loaded from {path} (step {self.global_step})")
