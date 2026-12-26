"""Save/resume model, optimizer, data and RNG state."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer, step: int,
         config: str, loader: dict, **extra) -> None:
    """Write a checkpoint atomically. step is the next step to run; extra keys are stored as given."""
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "config": config, "loader": loader, "rng": rng_state(), **extra}, temp)
    temp.replace(path)


def load(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer | None = None) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
