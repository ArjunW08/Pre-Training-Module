"""Tests for positional encodings."""

import torch

from ptm.models.components.positional.learned import LearnedPositional


def test_learned_positions():
    pos = LearnedPositional(block_size=8, d_model=4)
    assert pos.embed(torch.arange(5)).shape == (5, 4)
    q, k = torch.randn(1, 2, 5, 2), torch.randn(1, 2, 5, 2)
    assert pos.rotate(q, k, torch.arange(5)) == (q, k)
