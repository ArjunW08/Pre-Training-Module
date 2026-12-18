"""Main training loop: grad accumulation, mixed precision, clipping, eval hooks."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ptm.config import ExperimentConfig, to_yaml
from ptm.data.datasets.memmap_dataset import load_splits
from ptm.data.loader import ShardLoader
from ptm.data.tokenizers.tiktoken_wrapper import TiktokenTokenizer
from ptm.distributed import ddp, setup
from ptm.eval.perplexity import evaluate_loss
from ptm.logging.console_logger import ConsoleLogger
from ptm.metrics.throughput import Throughput
from ptm.models.builder import build_model
from ptm.registry import build
from ptm.training import (
    checkpoint,
    schedulers,  # noqa: F401  (registers the schedules)
)
from ptm.training.optim import factory  # noqa: F401  (registers the optimizers)
from ptm.utils.dtype import autocast, resolve
from ptm.utils.seed import seed_everything


class Trainer:
    def __init__(self, cfg: ExperimentConfig, model: nn.Module, optimizer: torch.optim.Optimizer,
                 schedule, train_loader: ShardLoader, val_loader: ShardLoader,
                 info: setup.DistInfo, logger: ConsoleLogger, tokenizer: TiktokenTokenizer | None = None):
        self.cfg, self.t, self.info, self.logger, self.tokenizer = cfg, cfg.train, info, logger, tokenizer
        self.raw, self.optimizer, self.schedule = model, optimizer, schedule
        self.train_loader, self.val_loader = train_loader, val_loader
        self.model = torch.compile(model) if self.t.compile else model
        if info.ddp:
            self.model = ddp.wrap(self.model, info.local_rank)
        dtype = resolve(self.t.dtype, info.device)
        self.autocast = lambda: autocast(info.device, dtype)
        self.accum = accumulation_steps(cfg, train_loader, info.world_size)

    def train_step(self, step: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """One optimizer step; returns the mean loss, the gradient norm before clipping, and the LR."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.info.device)
        for micro in range(self.accum):
            x, y = self.train_loader.next_batch()
            with ddp.sync_gradients(self.model, sync=micro == self.accum - 1):
                with self.autocast():
                    _, loss = self.model(x, y)
                loss = loss / self.accum
                total += loss.detach()
                loss.backward()
        total = setup.all_reduce_mean(total, self.info)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.t.grad_clip)
        lr = self.schedule(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        return total, norm, lr

    def validate(self) -> float:
        loss = evaluate_loss(self.model, self.val_loader, self.t.eval_batches, self.autocast)
        return setup.all_reduce_mean(loss, self.info).item()

    def sample(self, tokens: int = 64) -> str:
        start = torch.tensor([[self.tokenizer.eot]], device=self.info.device)
        self.raw.eval()
        out = self.raw.generate(start, tokens, temperature=1.0, top_k=50)
        return self.tokenizer.decode(out[0, 1:].tolist())

    def save(self, step: int) -> None:
        if self.info.is_main:
            checkpoint.save(Path(self.t.out_dir) / "latest.pt", self.raw, self.optimizer, step,
                            to_yaml(self.cfg), self.train_loader.state_dict())

    def fit(self, start_step: int, max_steps: int) -> float | None:
        t, tokens_per_step = self.t, self.t.tokens_per_step
        speed, val = Throughput(), None
        end = min(max_steps, t.stop_at_step) if t.stop_at_step else max_steps
        for step in range(start_step, end):
            if t.eval_every and step % t.eval_every == 0:
                val = self.validate()
                self.logger.log(step, val_loss=val)
            if t.sample_every and step and step % t.sample_every == 0 and self.tokenizer and self.info.is_main:
                self.logger.text(f"sample at step {step}: {self.sample()!r}")
            loss, norm, lr = self.train_step(step)
            speed.add(tokens_per_step)
            if step % t.log_every == 0 or step == max_steps - 1:
                self.logger.log(step, loss=loss.item(), lr=lr, grad_norm=norm.item(),
                                tokens_per_sec=round(speed.rate()), epoch=self.train_loader.epoch)
            if t.ckpt_every and (step + 1) % t.ckpt_every == 0:
                self.save(step + 1)
        if end > start_step:
            self.save(end)
            if t.eval_every and end == max_steps:
                val = self.validate()
                self.logger.log(max_steps, val_loss=val)
        return val


def accumulation_steps(cfg: ExperimentConfig, loader: ShardLoader, world_size: int) -> int:
    per_step = loader.B * loader.T * world_size
    if cfg.train.tokens_per_step % per_step:
        raise ValueError(f"tokens_per_step {cfg.train.tokens_per_step} is not a multiple of "
                         f"micro_batch_size * seq_len * world_size = {per_step}")
    return cfg.train.tokens_per_step // per_step


def run(cfg: ExperimentConfig) -> list[dict]:
    """Train from a config; returns the logged records (on rank 0)."""
    for module in cfg.imports:
        importlib.import_module(module)
    info = setup.init(cfg.train.device, cfg.distributed.backend)
    seed_everything(cfg.train.seed)
    if info.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    out = Path(cfg.train.out_dir)
    logger = ConsoleLogger(out, enabled=info.is_main)
    if info.is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(to_yaml(cfg))

    train_data, val_data, meta = load_splits(cfg.data.path, cfg.data.seq_len or cfg.model.block_size)
    tokenizer = TiktokenTokenizer(meta["tokenizer"]) if meta.get("tokenizer") else None
    if tokenizer and tokenizer.vocab_size > cfg.model.vocab_size:
        raise ValueError(f"tokenizer has {tokenizer.vocab_size} tokens; model.vocab_size is smaller")
    B = cfg.data.micro_batch_size
    train_loader = ShardLoader(train_data, B, info.rank, info.world_size, info.device)
    val_loader = ShardLoader(val_data, B, info.rank, info.world_size, info.device)
    accum = accumulation_steps(cfg, train_loader, info.world_size)
    max_steps = cfg.train.max_steps if cfg.train.max_steps > 0 else train_loader.batches_per_epoch() // accum

    model = build_model(cfg.model).to(info.device)
    optimizer = build("optimizer", asdict(cfg.optim), model=model, device_type=info.device.type)
    schedule = build("schedule", asdict(cfg.schedule), max_lr=cfg.optim.lr, max_steps=max_steps)
    start = 0
    latest = out / "latest.pt"
    if cfg.train.resume and latest.exists():
        state = checkpoint.load(latest, model, optimizer)
        start = state["step"]
        train_loader.load_state_dict(state["loader"])
        checkpoint.set_rng_state(state["rng"])
        logger.text(f"resumed from {latest} at step {start}")
    logger.text(f"{model.num_params():,} parameters on {info.device} x{info.world_size}; "
                f"{max_steps:,} steps of {cfg.train.tokens_per_step:,} tokens "
                f"({accum} micro-batches of {B} x {train_loader.T}); "
                f"{sum(len(s) for s in train_data.shards):,} training tokens")

    trainer = Trainer(cfg, model, optimizer, schedule, train_loader, val_loader, info, logger, tokenizer)
    val = trainer.fit(start, max_steps)
    if info.is_main:
        summary = {"steps": max_steps, "tokens_seen": max_steps * cfg.train.tokens_per_step,
                   "training_tokens": sum(len(s) for s in train_data.shards),
                   "epochs_started": train_loader.epoch + 1, "final_val_loss": val,
                   "data": cfg.data.path, "parameters": model.num_params()}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    setup.cleanup(info)
    return logger.history
