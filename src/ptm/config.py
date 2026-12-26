"""Typed config schemas plus YAML loading, merging and CLI overrides.

An experiment file names one file per group under `defaults` and may then
override any value:

    defaults: {model: gpt2_124m, data: tinystories, optim: adamw, schedule: cosine}
    model: {n_layers: 4}
    train: {max_steps: 2000}

Each group file (configs/model/gpt2_124m.yaml, ...) holds that group's keys
directly. Values are merged in this order: dataclass defaults, group files,
the experiment file, then command-line overrides such as train.max_steps=50.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
GROUPS = ("model", "data", "optim", "schedule", "distributed")


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    block_size: int = 1024
    d_model: int = 768
    n_layers: int = 12
    bias: bool = True
    dropout: float = 0.0
    tie_embeddings: bool = True
    init_std: float = 0.02
    block: str = "pre_norm"
    attention: dict[str, Any] = field(default_factory=lambda: {"type": "mha", "n_heads": 12})
    positional: dict[str, Any] = field(default_factory=lambda: {"type": "learned"})
    norm: dict[str, Any] = field(default_factory=lambda: {"type": "layernorm"})
    mlp: dict[str, Any] = field(default_factory=lambda: {"type": "gelu_mlp", "hidden_mult": 4})


@dataclass
class DataConfig:
    path: str = ""  # folder written by scripts/prepare_data.py
    hub: str = ""  # hf://datasets/OWNER/NAME/FOLDER: downloaded to path when path is not complete
    micro_batch_size: int = 16  # 0: the largest power of two that fits in GPU memory
    seq_len: int | None = None  # None means model.block_size


@dataclass
class OptimConfig:
    type: str = "adamw"
    lr: float = 6e-4
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1e-8
    weight_decay: float = 0.1


@dataclass
class ScheduleConfig:
    type: str = "cosine"
    warmup_steps: int = 715
    min_lr_ratio: float = 0.1


@dataclass
class DistributedConfig:
    backend: str = "nccl"


@dataclass
class TrainConfig:
    max_steps: int = 19073  # -1: one pass over the training shards
    stop_at_step: int = 0  # stop early and save (to split a run into parts); 0: run to max_steps
    tokens_per_step: int = 524288
    grad_clip: float = 1.0
    dtype: str = "auto"  # auto: bfloat16 on CUDA, float32 elsewhere
    compile: bool = False
    device: str = "auto"  # auto: cuda, then mps, then cpu
    seed: int = 1337
    out_dir: str = "runs/default"
    log_every: int = 10
    eval_every: int = 250
    eval_batches: int = 20
    ckpt_every: int = 1000
    sample_every: int = 0  # 0: never print samples
    resume: bool = True  # continue from out_dir/latest.pt (or the one on hub) when it exists
    max_hours: float = 0  # stop and save after this many hours of this process; 0: no limit
    hub: str = ""  # hf://OWNER/NAME: push checkpoints, logs and the final model there; resume from it


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    imports: list[str] = field(default_factory=list)  # modules that register experiment components


def load_config(path: str | Path, overrides: list[str] | None = None,
                configs: Path = CONFIGS) -> ExperimentConfig:
    cfg = OmegaConf.structured(ExperimentConfig)
    experiment = OmegaConf.load(path)
    for group, name in experiment.pop("defaults", {}).items():
        if group not in GROUPS:
            raise KeyError(f"unknown config group {group!r} in {path}; groups: {GROUPS}")
        cfg = OmegaConf.merge(cfg, {group: OmegaConf.load(configs / group / f"{name}.yaml")})
    cfg = OmegaConf.merge(cfg, experiment, OmegaConf.from_dotlist(overrides or []))
    return OmegaConf.to_object(cfg)


def to_yaml(cfg: ExperimentConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(cfg))
