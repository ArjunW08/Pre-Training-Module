"""LR schedules: cosine, linear, WSD (warmup-stable-decay)."""

import math

from ptm.registry import register


@register("schedule", "cosine")
class CosineSchedule:
    """Linear warmup to max_lr, then cosine decay to min_lr_ratio * max_lr at max_steps."""

    def __init__(self, max_lr: float, max_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1):
        self.max_lr, self.max_steps, self.warmup = max_lr, max_steps, warmup_steps
        self.min_lr = min_lr_ratio * max_lr

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return self.max_lr * (step + 1) / self.warmup
        if step >= self.max_steps:
            return self.min_lr
        progress = (step - self.warmup) / max(1, self.max_steps - self.warmup)
        return self.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (self.max_lr - self.min_lr)
