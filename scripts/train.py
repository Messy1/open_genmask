#!/usr/bin/env python3
"""Training script for GenMask segmentation model."""

import argparse
from contextlib import nullcontext
import os
import sys
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, DistributedSampler
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list

from genmask.config import GenMaskConfig
from genmask.training.config_io import apply_overrides, load_config_file
from genmask.training.dataset import (
    RefCOCODataset, SemanticSegDataset, GenerationDataset, ConcatDataset, collate_fn,
)
from genmask.training.run_dirs import make_timestamped_run_dir
from genmask.training.trainer import GenMaskTrainer


class TeeStream:
    """Write a stream to both the terminal and a line-buffered log file."""

    def __init__(self, terminal: TextIO, log_file: TextIO):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, data):
        self.terminal.write(data)
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()


def accumulation_sync_context(accelerator, model, accum_idx, accumulation_steps):
    """Synchronize DDP gradients only on the final accumulation micro-batch."""
    if accum_idx == accumulation_steps - 1:
        return nullcontext()
    return accelerator.no_sync(model)


def parse_args():
    parser = argparse.ArgumentParser(description="Train GenMask segmentation model")
    parser.add_argument("--config", type=str, default="configs/train_stage2_v2.yaml")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted key=value, e.g. training.max_iterations=200",
    )
    return parser.parse_args()


def build_model_config(cfg_dict: dict) -> GenMaskConfig:
    config = GenMaskConfig()
    model = cfg_dict.get("model", {})
    training = cfg_dict.get("training", {})
    data = cfg_dict.get("data", {})

    for key in [
        "project_root",
        "wan_model_path",
        "vlm_model_path",
        "conditioning_dim",
        "vae_injection",
        "seg_target_type",
        "seg_a",
        "timestep_scale",
        "adapter_path",
        "adapter_hidden_dim",
    ]:
        if key in model:
            setattr(config, key, model[key])

    config.per_device_batch_size = int(training.get("per_device_batch_size", config.per_device_batch_size))
    config.gradient_accumulation_steps = int(
        training.get("gradient_accumulation_steps", config.gradient_accumulation_steps)
    )
    config.max_iterations = int(training.get("max_iterations", config.max_iterations))
    config.max_checkpoints = int(training.get("max_checkpoints", config.max_checkpoints))
    config.learning_rate = float(training.get("learning_rate", config.learning_rate))
    config.min_learning_rate = float(training.get("min_learning_rate", config.min_learning_rate))
    config.scheduler_type = str(training.get("scheduler_type", config.scheduler_type))
    config.image_size = int(training.get("image_size", config.image_size))
    config.mixed_precision = str(training.get("mixed_precision", config.mixed_precision))
    config.output_dir = str(training.get("output_dir", config.output_dir))
    config.data_root_coco = str(data.get("data_root_coco", config.data_root_coco))
    config.data_root_semantic = str(data.get("data_root_semantic", config.data_root_semantic))
    return config


def main():
    args = parse_args()
    cfg_dict = apply_overrides(load_config_file(args.config), args.override)
    training_cfg = cfg_dict.get("training", {})
    data_cfg = cfg_dict.get("data", {})

    config = build_model_config(cfg_dict)
    save_every = int(training_cfg.get("save_every", 500))
    log_every = int(training_cfg.get("log_every", 10))
    resume = training_cfg.get("resume")
    reset_scheduler_on_resume = bool(
        training_cfg.get("reset_scheduler_on_resume", False)
    )
    datasets = data_cfg.get("datasets", ["refcoco", "ade20k", "coco-stuff"])
    split_by_default = str(data_cfg.get("split_by", "unc"))
    max_samples = data_cfg.get("max_samples")
    include_generation = bool(data_cfg.get("include_generation", True))

    # Trainer (creates Accelerator internally — the ONLY Accelerator instance)
    trainer = GenMaskTrainer(config)
    accelerator = trainer.accelerator
    num_gpus = accelerator.num_processes

    if accelerator.is_main_process:
        run_dir = make_timestamped_run_dir(config.output_dir, prefix="train")
    else:
        run_dir = None
    run_dir = broadcast_object_list([run_dir], from_process=0)[0]
    config.output_dir = run_dir

    log_handle = None
    if accelerator.is_main_process:
        log_name = str(training_cfg.get("log_file", "train.log"))
        log_path = os.path.join(config.output_dir, log_name)
        log_handle = open(log_path, "a", buffering=1)
        sys.stdout = TeeStream(sys.__stdout__, log_handle)
        sys.stderr = TeeStream(sys.__stderr__, log_handle)
        print(f"Log file: {log_path}")

    if resume:
        trainer.load_checkpoint(
            str(resume),
            reset_scheduler=reset_scheduler_on_resume,
        )

    eff_batch = config.per_device_batch_size * num_gpus * config.gradient_accumulation_steps
    if accelerator.is_main_process:
        print(f"Config: {args.config}")
        print(f"Run dir: {config.output_dir}")
        print(f"GPUs: {num_gpus}")
        print(f"Image size: {config.image_size}")
        print(f"Batch: {config.per_device_batch_size}/GPU × {num_gpus} GPUs × "
              f"{config.gradient_accumulation_steps} accum = {eff_batch} effective")
        print(f"Max iterations: {config.max_iterations}")
        print(f"Max checkpoints: {config.max_checkpoints}")
        print(f"Scheduler: {config.scheduler_type}")
        print(f"Learning rate: {config.learning_rate}")
        print(f"VAE injection: {config.vae_injection}")
        print(f"Segmentation target: {config.seg_target_type}")
        print(f"Adapter: {config.adapter_path or 'none'}")
        print(f"Generation data: {include_generation}")

    # Build segmentation dataset(s)
    seg_list = []
    for ds_name in datasets:
        if ds_name in ("refcoco", "refcoco+", "refcocog"):
            # refcocog uses "umd" split, others use "unc"
            split_by = "umd" if ds_name == "refcocog" else split_by_default
            ds = RefCOCODataset(
                data_root=config.data_root_coco,
                dataset_name=ds_name, split="train",
                split_by=split_by,
                image_size=config.image_size,
                max_samples=max_samples,
            )
        elif ds_name in ("ade20k", "coco-stuff", "voc"):
            ds = SemanticSegDataset(
                data_root=config.data_root_semantic,
                dataset_name=ds_name, split="train",
                image_size=config.image_size,
                max_samples=max_samples,
            )
        else:
            raise ValueError(f"Unsupported training dataset: {ds_name}")
        seg_list.append(ds)

    if len(seg_list) == 1:
        seg_dataset = seg_list[0]
    else:
        seg_dataset = ConcatDataset(seg_list)

    # Build dataloader(s)
    seg_sampler = DistributedSampler(
        seg_dataset, num_replicas=num_gpus,
        rank=accelerator.local_process_index, shuffle=True,
    ) if num_gpus > 1 else None

    seg_loader = DataLoader(
        seg_dataset, batch_size=config.per_device_batch_size,
        sampler=seg_sampler, shuffle=(seg_sampler is None),
        num_workers=2, collate_fn=collate_fn, pin_memory=True, drop_last=True,
    )
    if seg_sampler is not None:
        seg_sampler.set_epoch(trainer.global_step)

    if not include_generation:
        # Segmentation-only training
        gen_loader = None
        if accelerator.is_main_process:
            print("=" * 50)
            print(f"Training on {len(seg_dataset)} seg samples (NO generation data)")
            print(f"{config.max_iterations} iterations")
            print("=" * 50)
    else:
        # Build generation dataset (COCO captions)
        gen_dataset = GenerationDataset(
            data_root=config.data_root_coco,
            split="train",
            image_size=config.image_size,
            max_samples=max_samples,
        )
        gen_sampler = DistributedSampler(
            gen_dataset, num_replicas=num_gpus,
            rank=accelerator.local_process_index, shuffle=True,
        ) if num_gpus > 1 else None
        gen_loader = DataLoader(
            gen_dataset, batch_size=config.per_device_batch_size,
            sampler=gen_sampler, shuffle=(gen_sampler is None),
            num_workers=2, collate_fn=collate_fn, pin_memory=True, drop_last=True,
        )
        if gen_sampler is not None:
            gen_sampler.set_epoch(trainer.global_step)
        if accelerator.is_main_process:
            print("=" * 50)
            print(f"Training on {len(seg_dataset)} seg + {len(gen_dataset)} gen samples")
            print(f"{config.max_iterations} iterations, seg:gen = 1:1")
            print("=" * 50)

    running_loss = 0.0
    trainer.optimizer.zero_grad()
    seg_iter = iter(seg_loader)
    if gen_loader is not None:
        gen_iter = iter(gen_loader)

    while trainer.global_step < config.max_iterations:
        for accum_idx in range(config.gradient_accumulation_steps):
            micro_step = trainer.global_step * config.gradient_accumulation_steps + accum_idx

            if gen_loader is not None:
                # Alternate seg/gen batches for 1:1 mixing
                use_seg = micro_step % 2 == 0
            else:
                use_seg = True

            if use_seg:
                try:
                    batch = next(seg_iter)
                except StopIteration:
                    if seg_sampler is not None:
                        seg_sampler.set_epoch(trainer.global_step)
                    seg_iter = iter(seg_loader)
                    batch = next(seg_iter)
            else:
                try:
                    batch = next(gen_iter)
                except StopIteration:
                    if gen_sampler is not None:
                        gen_sampler.set_epoch(trainer.global_step)
                    gen_iter = iter(gen_loader)
                    batch = next(gen_iter)

            with accumulation_sync_context(
                accelerator,
                trainer.dit,
                accum_idx,
                config.gradient_accumulation_steps,
            ):
                loss_val = trainer.train_step(batch)
            running_loss += loss_val

        trainer.optimizer_step()

        if trainer.global_step % log_every == 0:
            avg_loss = running_loss / (log_every * config.gradient_accumulation_steps)
            if accelerator.is_main_process:
                lr = trainer.scheduler.get_last_lr()[0]
                print(f"Step {trainer.global_step}/{config.max_iterations} | "
                      f"Loss: {avg_loss:.6f} | LR: {lr:.2e}")
            running_loss = 0.0

        if trainer.global_step > 0 and trainer.global_step % save_every == 0:
            trainer.save_checkpoint(
                os.path.join(config.output_dir, f"checkpoint-{trainer.global_step}.pt")
            )

    trainer.save_checkpoint(os.path.join(config.output_dir, "checkpoint-final.pt"))
    if accelerator.is_main_process:
        print("Training complete!")
        if log_handle is not None:
            log_handle.flush()


if __name__ == "__main__":
    main()
