"""Conditioning adapters for GenMask."""

import torch
import torch.nn as nn


class QwenToWanAdapter(nn.Module):
    """Project frozen Qwen2.5-VL hidden states into Wan's umT5-sized space."""

    def __init__(self, in_dim: int = 3584, out_dim: int = 4096, hidden_dim: int | None = None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        if hidden_dim is None:
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, out_dim, bias=False),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden_dim, bias=False),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim, bias=False),
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states)
