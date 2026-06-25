"""Configuration for GenMask segmentation model."""

from dataclasses import dataclass, field
from pathlib import Path


def _project_root() -> str:
    return str(Path(__file__).resolve().parents[1])


@dataclass
class GenMaskConfig:
    """Configuration for GenMask - segmentation only."""

    # ---- Model paths ----
    project_root: str = field(default_factory=_project_root)
    wan_model_path: str = "models/Wan2.1-T2V-1.3B"
    vlm_model_path: str = field(
        default="models/Qwen2.5-VL-7B-Instruct"
    )

    # ---- DiT architecture (Wan-2.1 1.3B) ----
    dit_patch_size: tuple = (1, 2, 2)
    dit_num_attention_heads: int = 12
    dit_attention_head_dim: int = 128   # inner_dim = 12 * 128 = 1536
    dit_in_channels: int = 16   # native T2V, temporal concat for VAE
    dit_out_channels: int = 16  # mask velocity only
    dit_text_dim: int = 4096            # original T5 output dim (will be replaced by VLM)
    conditioning_dim: int = 3584        # actual DiT condition dim used by this run
    dit_freq_dim: int = 256
    dit_ffn_dim: int = 8960
    dit_num_layers: int = 30
    dit_cross_attn_norm: bool = True
    dit_qk_norm: str = "rms_norm_across_heads"
    dit_eps: float = 1e-6

    # ---- VLM config (Qwen2.5-VL-7B) ----
    vlm_hidden_size: int = 3584
    vlm_freeze: bool = True
    adapter_path: str | None = None
    adapter_hidden_dim: int | None = None

    # ---- VAE config ----
    vae_z_dim: int = 16
    vae_spatial_scale: int = 8
    vae_temporal_scale: int = 4  # but we use single frame (T=1)
    vae_injection: str = "temporal"  # "temporal" | "none"
    seg_target_type: str = "binary_mask"  # "binary_mask" | "foreground_cutout"

    # ---- Timestep sampling (Eq. 6/7) ----
    seg_a: float = 0.05  # long-tailed distribution parameter
    timestep_scale: float = 1000.0  # Wan/FlowMatch timestep embedding scale

    # ---- Training ----
    learning_rate: float = 5e-5
    min_learning_rate: float = 1e-5
    scheduler_type: str = "cosine"  # "cosine" | "constant"
    per_device_batch_size: int = 1
    global_batch_size: int = 1024
    gradient_accumulation_steps: int = 128  # per_device_batch_size * accum * num_gpus = global_batch_size
    max_iterations: int = 8000
    image_size: int = 512
    mixed_precision: str = "bf16"
    max_checkpoints: int = 3

    # ---- Inference ----
    inference_timestep: float = 0.0  # pure noise (s=0 in fixed formulation)

    # ---- Data ----
    data_root_coco: str = "data/coco"
    data_root_semantic: str = "data"
    mask_supervision: str = "mse_latent"  # "mse_latent" | "bce_rgb" | "bce_linear"

    @property
    def dit_inner_dim(self) -> int:
        return self.dit_num_attention_heads * self.dit_attention_head_dim  # 1536

    output_dir: str = "output"

    def __post_init__(self):
        self.gradient_accumulation_steps = max(
            1, self.global_batch_size // (self.per_device_batch_size * 8)  # assume 8 GPUs
        )
