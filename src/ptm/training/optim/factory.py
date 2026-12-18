"""Optimizer construction and parameter groups (e.g. no weight decay)."""

import torch
from torch import nn

from ptm.registry import register


def decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """2-D weights (matmuls, embeddings) get weight decay; biases and norm weights do not."""
    params = [p for p in model.parameters() if p.requires_grad]  # tied weights appear once
    return [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]


@register("optimizer", "adamw")
def adamw(model: nn.Module, lr: float, betas: list[float], eps: float, weight_decay: float,
          device_type: str = "cpu") -> torch.optim.AdamW:
    return torch.optim.AdamW(decay_groups(model, weight_decay), lr=lr, betas=tuple(betas), eps=eps,
                             fused=device_type == "cuda")
