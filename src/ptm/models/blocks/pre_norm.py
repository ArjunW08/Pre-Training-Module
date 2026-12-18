"""Pre-norm residual block: x + attn(norm(x)), then x + mlp(norm(x))."""

from typing import Any

from torch import Tensor

from ptm.models.interfaces import Block, PositionalEncoding
from ptm.registry import build, register


@register("block", "pre_norm")
class PreNormBlock(Block):
    def __init__(self, d_model: int, attention: dict[str, Any], mlp: dict[str, Any],
                 norm: dict[str, Any], bias: bool = True, dropout: float = 0.0):
        super().__init__()
        self.norm1 = build("norm", norm, d_model=d_model, bias=bias)
        self.attn = build("attention", attention, d_model=d_model, bias=bias, dropout=dropout)
        self.norm2 = build("norm", norm, d_model=d_model, bias=bias)
        self.mlp = build("mlp", mlp, d_model=d_model, bias=bias, dropout=dropout)

    def forward(self, x: Tensor, pos: PositionalEncoding, positions: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), pos, positions)
        return x + self.mlp(self.norm2(x))
