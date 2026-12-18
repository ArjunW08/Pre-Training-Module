"""Tests for feed-forward layers."""

import torch

from ptm.models.components.mlp.gelu_mlp import GeluMLP


def test_gelu_mlp_shapes():
    mlp = GeluMLP(d_model=32)
    assert mlp.up.out_features == 128
    assert mlp(torch.randn(2, 5, 32)).shape == (2, 5, 32)
    assert mlp.down.residual_projection
