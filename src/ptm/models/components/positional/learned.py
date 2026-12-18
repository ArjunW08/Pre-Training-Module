"""Learned absolute position embeddings."""

from torch import Tensor, nn

from ptm.models.interfaces import PositionalEncoding
from ptm.registry import register


@register("positional", "learned")
class LearnedPositional(PositionalEncoding):
    def __init__(self, block_size: int, d_model: int):
        super().__init__()
        self.weight = nn.Embedding(block_size, d_model)

    def embed(self, positions: Tensor) -> Tensor:
        return self.weight(positions)
