"""Multi-head attention."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ptm.models.interfaces import Attention, PositionalEncoding, residual_projection
from ptm.registry import register


@register("attention", "mha")
class MultiHeadAttention(Attention):
    def __init__(self, d_model: int, n_heads: int, bias: bool = True, dropout: float = 0.0,
                 sdpa: bool = True):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads, self.dropout, self.sdpa = n_heads, dropout, sdpa
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = residual_projection(nn.Linear(d_model, d_model, bias=bias))
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, pos: PositionalEncoding, positions: Tensor) -> Tensor:
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
                   for t in self.qkv(x).split(C, dim=2))
        q, k = pos.rotate(q, k, positions)
        dropout = self.dropout if self.training else 0.0
        if self.sdpa:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            weights = F.dropout(scores.masked_fill(future, float("-inf")).softmax(-1), dropout)
            y = weights @ v
        return self.resid_dropout(self.proj(y.transpose(1, 2).contiguous().view(B, T, C)))
