"""Dtype and mixed-precision helpers."""

from contextlib import nullcontext

import torch

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def bf16_supported() -> bool:
    """Whether the GPU runs bfloat16 natively (A100, L4, H100: yes; T4, V100: no)."""
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch has no including_emulation
        return torch.cuda.is_bf16_supported()


def resolve(name: str, device: torch.device) -> torch.dtype:
    """'auto' is bfloat16 on GPUs that support it and float32 otherwise.

    float16 has no gradient scaler here, so 'auto' never picks it.
    """
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" and bf16_supported() else torch.float32
    return DTYPES[name]


def autocast(device: torch.device, dtype: torch.dtype):
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)
