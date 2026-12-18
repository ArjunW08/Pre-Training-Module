"""Validation loss and perplexity."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

import torch
from torch import nn

from ptm.data.loader import ShardLoader


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: ShardLoader, batches: int,
                  autocast: Callable[[], AbstractContextManager] = nullcontext) -> torch.Tensor:
    """Mean loss over the first `batches` batches of the loader (it is reset first)."""
    was_training = model.training
    model.eval()
    loader.reset()
    total = torch.zeros((), device=loader.device)
    for _ in range(batches):
        x, y = loader.next_batch()
        with autocast():
            _, loss = model(x, y)
        total += loss.detach().float()
    model.train(was_training)
    return total / batches
