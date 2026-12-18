"""Tiny model overfits a single batch."""

import torch

from ptm.config import ModelConfig
from ptm.models.builder import build_model
from ptm.training.optim.factory import adamw
from tests.helpers import synthetic_data, tiny_config


def test_overfits_one_batch():
    torch.manual_seed(0)
    model = build_model(ModelConfig(vocab_size=64, block_size=16, d_model=64, n_layers=2,
                                    attention={"type": "mha", "n_heads": 4}))
    optimizer = adamw(model, lr=3e-3, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.0)
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_training_run_lowers_loss(tmp_path):
    from ptm.training.trainer import run

    data = synthetic_data(tmp_path / "data")
    history = run(tiny_config(data, tmp_path / "run", "train.max_steps=60", "optim.lr=3e-3",
                              "train.eval_every=30", "train.eval_batches=4"))
    losses = [r["loss"] for r in history if "loss" in r]
    vals = [r["val_loss"] for r in history if "val_loss" in r]
    assert losses[-1] < losses[0] - 1.5
    assert vals[-1] < vals[0] - 1.5
    assert (tmp_path / "run" / "summary.json").exists()
