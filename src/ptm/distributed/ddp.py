"""DistributedDataParallel wrapping."""

from contextlib import nullcontext

from torch import nn
from torch.nn.parallel import DistributedDataParallel


def wrap(model: nn.Module, local_rank: int) -> DistributedDataParallel:
    return DistributedDataParallel(model, device_ids=[local_rank])


def sync_gradients(model: nn.Module, sync: bool):
    """Skip DDP's gradient all-reduce on all but the last micro-step of an accumulation."""
    if isinstance(model, DistributedDataParallel) and not sync:
        return model.no_sync()
    return nullcontext()
