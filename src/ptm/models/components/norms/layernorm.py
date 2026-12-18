"""LayerNorm."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ptm.registry import register


@register("norm", "layernorm")
class LayerNorm(nn.Module):
    def __init__(self, d_model: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)
