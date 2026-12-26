"""Main training loop: grad accumulation, mixed precision, clipping, eval hooks.

run() is built to survive preemptible machines such as Colab: it downloads the
data (data.hub), resumes from the local or pushed checkpoint (train.hub), picks
a micro-batch that fits the GPU it lands on, stops cleanly after
train.max_hours or on SIGINT/SIGTERM (saving and pushing first), stops on a
non-finite loss instead of burning compute, and pushes every checkpoint, the
log and the finished model to the Hub.
"""

import copy
import gc
import importlib
import json
import math
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ptm import hub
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


class StopSignals:
    """While training, SIGINT and SIGTERM ask for a stop after the current step.

    The run then saves and pushes like at the end of train.max_hours, so stopping a job
    (Ctrl-C, `kill`, a machine shutting down) loses no steps. A second SIGINT stops at
    once; repeated SIGTERMs (a parent dying sends one too) are ignored. Before training
    starts (downloads, compilation) there is nothing to save, and both stop at once.
    """

    def __init__(self):
        self.received: str | None = None
        self.training = False
        self._old = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self._old[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc):
        for sig, handler in self._old.items():
            signal.signal(sig, handler)

    def _handle(self, sig, frame):
        name = signal.Signals(sig).name
        if not self.training or (self.received and sig == signal.SIGINT):
            raise KeyboardInterrupt(name)
        if not self.received:
            self.received = name
            print(f"\n{name}: stopping after this step, then saving and pushing "
                  f"(another Ctrl-C stops at once and loses the steps since the last checkpoint)", flush=True)


class Trainer:
    def __init__(self, cfg: ExperimentConfig, model: nn.Module, optimizer: torch.optim.Optimizer,
                 schedule, train_loader: ShardLoader, val_loader: ShardLoader,
                 info: setup.DistInfo, logger: ConsoleLogger, tokenizer: TiktokenTokenizer | None = None,
                 on_save: Callable[[int], None] | None = None, signals: StopSignals | None = None):
        self.cfg, self.t, self.info, self.logger, self.tokenizer = cfg, cfg.train, info, logger, tokenizer
        self.raw, self.optimizer, self.schedule = model, optimizer, schedule
        self.train_loader, self.val_loader, self.on_save = train_loader, val_loader, on_save
        self.signals = signals
        self.model = torch.compile(model) if self.t.compile else model
        if info.ddp:
            self.model = ddp.wrap(self.model, info.local_rank)
        dtype = resolve(self.t.dtype, info.device)
        self.autocast = lambda: autocast(info.device, dtype)
        self.accum = accumulation_steps(cfg, train_loader, info.world_size)
        self.max_steps = cfg.train.max_steps
        self.deadline = time.monotonic() + self.t.max_hours * 3600 if self.t.max_hours > 0 else None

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
                            to_yaml(self.cfg), self.train_loader.state_dict(), max_steps=self.max_steps)
            if self.on_save:
                self.on_save(step)

    def stop_reason(self) -> str | None:
        """Why to stop after this step (rank 0 decides for every rank), or None."""
        if self.signals is None and self.deadline is None:
            return None
        reason = None
        if self.signals and self.signals.received:
            reason = f"{self.signals.received} received"
        elif self.deadline is not None and time.monotonic() > self.deadline:
            reason = f"train.max_hours ({self.t.max_hours}) reached"
        if not setup.broadcast_flag(reason is not None, self.info):
            return None
        return reason or "rank 0 is stopping"

    def fit(self, start_step: int, max_steps: int) -> tuple[int, float | None]:
        """Train from start_step; returns the step reached and the last validation loss."""
        t, tokens_per_step = self.t, self.t.tokens_per_step
        self.max_steps = max_steps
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
                loss_value, rate = loss.item(), speed.rate()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"loss is {loss_value} at step {step}; the last good checkpoint "
                                             f"is {Path(t.out_dir) / 'latest.pt'}. Lower optim.lr or check the data.")
                self.logger.log(step, loss=loss_value, lr=lr, grad_norm=norm.item(), tokens_per_sec=round(rate),
                                epoch=self.train_loader.epoch,
                                eta_h=round((max_steps - step - 1) * tokens_per_step / max(rate, 1) / 3600, 2))
            if t.ckpt_every and (step + 1) % t.ckpt_every == 0:
                self.save(step + 1)
            reason = self.stop_reason()
            if reason:
                self.logger.text(f"{reason}; stopping at step {step + 1}")
                end = step + 1
                break
        if end > start_step:
            if not (t.ckpt_every and end % t.ckpt_every == 0):
                self.save(end)
            if t.eval_every and end == max_steps:
                val = self.validate()
                self.logger.log(max_steps, val_loss=val)
        return end, val


def accumulation_steps(cfg: ExperimentConfig, loader: ShardLoader, world_size: int) -> int:
    per_step = loader.B * loader.T * world_size
    if cfg.train.tokens_per_step % per_step:
        raise ValueError(f"tokens_per_step {cfg.train.tokens_per_step} is not a multiple of "
                         f"micro_batch_size * seq_len * world_size = {per_step}")
    return cfg.train.tokens_per_step // per_step


def find_micro_batch(cfg: ExperimentConfig, model: nn.Module, info: setup.DistInfo, dtype: torch.dtype) -> int:
    """The largest power-of-two micro-batch (at most 64) that fits, for data.micro_batch_size=0.

    On CUDA each candidate runs a forward, backward and optimizer step on a copy of the
    model, which holds an extra copy of the weights, so the choice has some headroom.
    Elsewhere it is 16 (or the largest candidate below that).
    """
    T = cfg.data.seq_len or cfg.model.block_size
    candidates = [b for b in (64, 32, 16, 8, 4, 2, 1)
                  if cfg.train.tokens_per_step % (b * T * info.world_size) == 0]
    if not candidates:
        raise ValueError(f"tokens_per_step {cfg.train.tokens_per_step} is not a multiple of "
                         f"seq_len * world_size = {T * info.world_size}")
    if info.device.type != "cuda":
        chosen = next((b for b in candidates if b <= 16), candidates[-1])
    else:
        chosen = next((b for b in candidates if _fits(cfg, model, b, T, info.device, dtype)), 0)
        if not chosen:
            raise RuntimeError("even a micro-batch of 1 sequence does not fit in GPU memory")
    return setup.all_reduce_min(chosen, info)


def _fits(cfg: ExperimentConfig, model: nn.Module, batch: int, T: int, device: torch.device,
          dtype: torch.dtype) -> bool:
    probe = copy.deepcopy(model)
    optimizer = build("optimizer", asdict(cfg.optim), model=probe, device_type=device.type)
    try:
        x = torch.randint(0, cfg.model.vocab_size, (batch, T), device=device)
        with autocast(device, dtype):
            _, loss = probe(x, x)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        x = loss = None
        del probe, optimizer
        gc.collect()
        torch.cuda.empty_cache()


def run(cfg: ExperimentConfig) -> list[dict]:
    """Train from a config; returns the logged records (on rank 0)."""
    for module in cfg.imports:
        importlib.import_module(module)
    if not cfg.data.path:
        raise ValueError("data.path is not set (pass data.path=FOLDER on the command line)")
    info = setup.init(cfg.train.device, cfg.distributed.backend)
    seed_everything(cfg.train.seed)
    if info.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    out = Path(cfg.train.out_dir)
    logger = ConsoleLogger(out, enabled=info.is_main)
    sync = hub.RunSync(cfg.train.hub, out) if cfg.train.hub and info.is_main else None
    try:
        with StopSignals() as signals:
            return _run(cfg, info, out, logger, sync, signals)
    finally:
        if sync:
            sync.wait()
        setup.cleanup(info)


def _run(cfg: ExperimentConfig, info: setup.DistInfo, out: Path, logger: ConsoleLogger,
         sync: hub.RunSync | None, signals: StopSignals) -> list[dict]:
    if info.local_rank == 0 and cfg.data.hub:
        hub.fetch_dataset(cfg.data.hub, cfg.data.path)
    if sync and cfg.train.resume and sync.pull():
        logger.text(f"downloaded the checkpoint and log from {cfg.train.hub}")
    setup.barrier(info)
    if info.is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(to_yaml(cfg))

    train_data, val_data, meta = load_splits(cfg.data.path, cfg.data.seq_len or cfg.model.block_size)
    tokenizer = TiktokenTokenizer(meta["tokenizer"]) if meta.get("tokenizer") else None
    if tokenizer and tokenizer.vocab_size > cfg.model.vocab_size:
        raise ValueError(f"tokenizer has {tokenizer.vocab_size} tokens; model.vocab_size is smaller")
    model = build_model(cfg.model).to(info.device)
    dtype = resolve(cfg.train.dtype, info.device)
    if info.device.type == "cuda" and dtype == torch.float32 and cfg.train.dtype == "auto":
        logger.text(f"WARNING: {torch.cuda.get_device_name(info.device)} has no bfloat16; training in float32 "
                    f"will be several times slower (use an A100, L4 or H100)")
    B = cfg.data.micro_batch_size or find_micro_batch(cfg, model, info, dtype)
    train_loader = ShardLoader(train_data, B, info.rank, info.world_size, info.device)
    val_loader = ShardLoader(val_data, B, info.rank, info.world_size, info.device)
    accum = accumulation_steps(cfg, train_loader, info.world_size)
    optimizer = build("optimizer", asdict(cfg.optim), model=model, device_type=info.device.type)

    start, state, latest = 0, None, out / "latest.pt"
    if cfg.train.resume and latest.exists():
        state = checkpoint.load(latest, model, optimizer)
        start = state["step"]
        train_loader.load_state_dict(state["loader"])
        checkpoint.set_rng_state(state["rng"])
        logger.text(f"resumed from {latest} at step {start}")
    if cfg.train.max_steps > 0:
        max_steps = cfg.train.max_steps
    elif state and state.get("max_steps", 0) > 0:
        max_steps = state["max_steps"]  # keeps the schedule if this machine picked another micro-batch
    else:
        max_steps = train_loader.batches_per_epoch() // accum
    schedule = build("schedule", asdict(cfg.schedule), max_lr=cfg.optim.lr, max_steps=max_steps)
    training_tokens = sum(len(s) for s in train_data.shards)
    logger.text(f"{model.num_params():,} parameters on {info.device} x{info.world_size} ({dtype}); "
                f"{max_steps:,} steps of {cfg.train.tokens_per_step:,} tokens "
                f"({accum} micro-batches of {B} x {train_loader.T}); {training_tokens:,} training tokens")
    if start >= max_steps:
        logger.text(f"the run already reached step {max_steps}; nothing to do")
        if sync and not hub.run_finished(cfg.train.hub):  # the earlier final push did not arrive
            old = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
            _finish(cfg, out, sync, model, logger, {
                **old, "finished": True, "step": start, "steps": max_steps,
                "tokens_seen": start * cfg.train.tokens_per_step, "training_tokens": training_tokens,
                "final_val_loss": old.get("final_val_loss"), "data": cfg.data.path,
                "parameters": model.num_params()})
        return logger.history

    on_save = (lambda step: sync.push(f"step {step}/{max_steps}")) if sync else None
    trainer = Trainer(cfg, model, optimizer, schedule, train_loader, val_loader, info, logger, tokenizer, on_save,
                      signals)
    started = time.monotonic()
    signals.training = True
    end, val = trainer.fit(start, max_steps)
    if info.is_main:
        _finish(cfg, out, sync, model, logger, {
            "finished": end >= max_steps, "step": end, "steps": max_steps,
            "tokens_seen": end * cfg.train.tokens_per_step, "training_tokens": training_tokens,
            "epochs_started": train_loader.epoch + 1, "final_val_loss": val, "data": cfg.data.path,
            "parameters": model.num_params(), "micro_batch_size": B,
            "hours_this_session": round((time.monotonic() - started) / 3600, 3)})
    return logger.history


def _finish(cfg: ExperimentConfig, out: Path, sync: hub.RunSync | None, model: nn.Module,
            logger: ConsoleLogger, summary: dict) -> None:
    """Write summary.json; with train.hub, push it with the run (and the Hugging Face model when finished)."""
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not sync:
        return
    folders = _export_hf(model, cfg, out / "hf", logger) if summary["finished"] else ()
    sync.push(f"{'finished' if summary['finished'] else 'stopped'} at step {summary['step']}/{summary['steps']}",
              folders=folders, wait=True)
    if sync.error:
        raise RuntimeError(f"the final push to {cfg.train.hub} failed: {sync.error}. The run is saved in "
                           f"{out}; run it again to retry the push.")


def _export_hf(model: nn.Module, cfg: ExperimentConfig, folder: Path, logger: ConsoleLogger) -> tuple[str, ...]:
    """Write the Hugging Face version of a finished GPT-2 run; returns the folders to push."""
    from ptm.models.hf_gpt2 import save_pretrained

    try:
        save_pretrained(model.state_dict(), asdict(cfg.model), str(folder))
    except Exception as error:  # noqa: BLE001  (an optional extra: never lose the run over it)
        logger.text(f"note: no Hugging Face export ({type(error).__name__}: {error})")
        return ()
    return (folder.name,)
