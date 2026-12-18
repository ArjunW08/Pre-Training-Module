"""Tests for normalization layers."""

import torch

from ptm.models.components.norms.layernorm import LayerNorm


def test_layernorm_matches_torch():
    x = torch.randn(2, 5, 16)
    ours, reference = LayerNorm(16), torch.nn.LayerNorm(16)
    torch.testing.assert_close(ours(x), reference(x))
    assert LayerNorm(16, bias=False).bias is None
