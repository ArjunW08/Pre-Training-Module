"""The checks before moving on from Phase B: parameter count and loss at init."""

import math

import torch

from ptm.config import ModelConfig
from ptm.models.builder import build_model


def test_gpt2_parameter_count():
    assert build_model(ModelConfig(vocab_size=50257)).num_params() == 124_439_808
    assert build_model(ModelConfig(vocab_size=50304)).num_params() == 124_475_904


def test_loss_at_init_is_about_uniform():
    torch.manual_seed(0)
    model = build_model(ModelConfig(vocab_size=50257, n_layers=2))
    idx, targets = torch.randint(0, 50257, (2, 2, 128))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(50257)) < 0.2


def test_generate_appends_tokens():
    model = build_model(ModelConfig(vocab_size=100, block_size=16, d_model=32, n_layers=1,
                                    attention={"type": "mha", "n_heads": 2})).eval()
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=20, top_k=5)
    assert out.shape == (1, 23)
