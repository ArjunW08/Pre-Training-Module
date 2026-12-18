"""Shape, causality and equivalence tests for attention variants."""

import torch

from ptm.models.components.attention.mha import MultiHeadAttention
from ptm.models.interfaces import PositionalEncoding


def make(sdpa):
    torch.manual_seed(0)
    return MultiHeadAttention(d_model=64, n_heads=4, sdpa=sdpa).eval()


def run(attn, x):
    return attn(x, PositionalEncoding(), torch.arange(x.size(1)))


def test_shape():
    x = torch.randn(2, 10, 64)
    assert run(make(True), x).shape == (2, 10, 64)


def test_sdpa_matches_explicit_softmax():
    x = torch.randn(2, 10, 64)
    explicit, fused = make(False), make(True)
    fused.load_state_dict(explicit.state_dict())
    torch.testing.assert_close(run(fused, x), run(explicit, x), atol=1e-5, rtol=1e-5)


def test_future_tokens_do_not_change_earlier_outputs():
    for sdpa in (False, True):
        attn = make(sdpa)
        x = torch.randn(1, 10, 64)
        changed = x.clone()
        changed[:, 6:] = torch.randn(1, 4, 64)
        torch.testing.assert_close(run(attn, x)[:, :6], run(attn, changed)[:, :6])
        assert not torch.allclose(run(attn, x)[:, 6:], run(attn, changed)[:, 6:])
