"""Weight initialization schemes (normal, scaled, muP)."""

import math

from torch import nn


def init_gpt2(model: nn.Module, n_layers: int, std: float = 0.02) -> None:
    """GPT-2 init: normal(0, std) weights and zero biases.

    Layers marked as residual projections get std / sqrt(2 * n_layers), so the
    residual stream does not grow with depth (two such layers per block).
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            scale = 1 / math.sqrt(2 * n_layers) if getattr(module, "residual_projection", False) else 1
            nn.init.normal_(module.weight, mean=0.0, std=std * scale)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
