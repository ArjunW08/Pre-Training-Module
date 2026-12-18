"""Abstract base classes (contracts) every model component must satisfy.

Positional encodings act in one of two places. Learned and sinusoidal
positions are added to the token embeddings (`embed`). Rotary positions act
on queries and keys inside attention (`rotate`). A PositionalEncoding may use
either hook; the unused one is a no-op. The model calls `embed` once, and every
attention layer receives the PositionalEncoding and calls `rotate`.
"""

from abc import ABC, abstractmethod

from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    def embed(self, positions: Tensor) -> Tensor | None:
        """(T,) positions to a (T, d_model) tensor added to the embeddings, or None."""
        return None

    def rotate(self, q: Tensor, k: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Queries and keys of shape (B, heads, T, head_dim), changed in place of attention."""
        return q, k


class Attention(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor, pos: PositionalEncoding, positions: Tensor) -> Tensor:
        """(B, T, d_model) to (B, T, d_model); causal."""


class MLP(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """(B, T, d_model) to (B, T, d_model)."""


class Block(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: Tensor, pos: PositionalEncoding, positions: Tensor) -> Tensor:
        """(B, T, d_model) to (B, T, d_model)."""


def residual_projection(layer: nn.Linear) -> nn.Linear:
    """Mark a layer that writes into the residual stream; init.py scales its std down."""
    layer.residual_projection = True
    return layer
