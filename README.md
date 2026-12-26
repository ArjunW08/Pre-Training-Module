# Pre-Training-Module

A modular PyTorch library for pre-training LLMs and testing new architecture research.

Models are built from small, swappable components: attention, positional encoding,
normalization, MLP/MoE and block layout. A YAML config chooses which components to use.
To try a new idea, you write one new component, register it, and change one line in a
config. You do not change the model or the trainer.

> **Status:** GPT-2 124M works end to end (Phases A to F of
> `GPT2_124M_Implementation_Checklist.pdf`). The model matches Hugging Face's GPT-2 logits
> exactly, and the data and training scripts run on preemptible machines such as Colab
> (Hub-backed data and checkpoints, exact resume). Modules outside that path (MoE, RoPE,
> GQA, FSDP, ...) are still placeholders with a docstring that says what belongs in them.

## GPT-2 124M in four commands

```bash
pip install -e ".[dev,hf]"
python -m pytest                                   # 49 tests; the parity test downloads gpt2
python scripts/prepare_data.py data/tinystories --hf roneneldan/TinyStories \
    --max-docs 300000 --val-tokens 1000000
python scripts/train.py configs/experiments/gpt2_tinystories.yaml   # laptop check (MPS)
```

Any setting can be overridden on the command line (`train.max_steps=50`,
`data.micro_batch_size=16`). A run writes `runs/NAME/config.yaml`, `log.jsonl` (every
logged value, for plots), `latest.pt` and `summary.json`, and continues from `latest.pt`
when restarted. `train.max_steps=-1` trains for one pass over the training shards;
`train.stop_at_step=N` or `train.max_hours=H` stops early and saves, to split a run into parts.

## From raw text to one model per dataset

The usual job: a few raw-text datasets (local files, or files in a Hugging Face dataset
repo), one GPT-2 124M per dataset. Two steps, each safe to rerun after any interruption:

1. **Tokenize** each dataset and push the shards to a dataset repo, one folder per dataset
   (`notebooks/colab_prepare.ipynb` on a Colab CPU runtime does this for a list of datasets):

   ```bash
   python scripts/prepare_data.py data/tok/justext \
       --files hf://datasets/OWNER/TEXT_REPO/justext.jsonl.zst \
       --push-to hf://datasets/OWNER/TOKENS_REPO/justext --val-tokens 10000000
   ```

   `--files` takes local globs or `hf://` files, folders or globs of `.jsonl`, `.parquet` or
   `.txt`, optionally `.zst`/`.gz`. Unusable records are skipped and counted (more than 1%
   fails the run). A dataset already on the Hub is skipped.

2. **Train** one model per dataset (`notebooks/colab_train.ipynb` on a Colab GPU runtime):

   ```bash
   python scripts/train_many.py configs/experiments/gpt2_124m_pretrain.yaml \
       --tokens hf://datasets/OWNER/TOKENS_REPO --results 'hf://OWNER/gpt2-124m-{name}' \
       --runs justext resiliparse trafilatura oxtract [--session-hours 8] [train.max_steps=2000]
   ```

   Add `--plan --units-per-hour U --budget-units B` first: it measures this GPU's speed and
   prints the hours and compute units each run needs. Each run downloads its shards
   (`data.hub`), picks the largest micro-batch that fits (`data.micro_batch_size=0`), pushes a
   checkpoint every 250 steps to its own private model repo (`train.hub`) and, when finished,
   a Hugging Face `GPT2LMHeadModel` under `hf/`. Rerunning skips finished runs and resumes the
   interrupted one from its pushed checkpoint, on any machine. `--nproc N` uses torchrun.

After training, `scripts/evaluate.py CKPT DATA` gives loss and perplexity; both may be
`hf://` (a run repo and a token folder). The notebook's last cell evaluates every model on
every dataset's validation shard, the comparison that is fair across datasets.
`scripts/export_hf.py CKPT OUT` writes a Hugging Face GPT-2 for lm-evaluation-harness.

## Design

1. **Registry.** Each component registers itself under a kind and a name:

   ```python
   @register("attention", "gqa")
   class GroupedQueryAttention(AttentionBase): ...
   ```

2. **Config-driven assembly.** `build_model(cfg)` reads the config, finds each component in
   the registry and creates it. So known architectures (GPT-2, Llama, Mistral) are configs,
   not separate code:

   ```yaml
   model:
     d_model: 2048
     n_layers: 24
     block: pre_norm
     attention: {type: gqa, n_heads: 16, n_kv_heads: 4, qk_norm: true}
     positional: {type: rope, theta: 500000}
     norm: {type: rmsnorm, eps: 1e-5}
     mlp: {type: swiglu, hidden_mult: 2.67}
   ```

3. **Fixed interfaces.** `src/ptm/models/interfaces.py` defines the contract for each
   component kind. Any component that follows its contract can replace another of the
   same kind.

4. **Experiments as plugins.** New ideas go in `experiments/<name>/`. The run config
   imports the experiment, the import registers its component, and `src/` does not change.
   If an idea works, move it into `src/ptm/models/components/`.

## Repository layout

```
configs/                 YAML configs, one folder per concern
  model/                 Architectures (gpt2_124m, llama_1b, mistral_7b, moe_small)
  data/                  Datasets and mixtures
  optim/                 Optimizers
  schedule/              LR schedules
  distributed/           Single GPU, DDP, FSDP
  experiments/           Full run configs that combine the above

src/ptm/                 The library
  registry.py            Component registration and lookup
  config.py              Config schemas, YAML loading, overrides
  models/
    interfaces.py        Contracts for each component kind
    builder.py           build_model(cfg)
    causal_lm.py         Generic decoder-only LM
    init.py              Weight initialization schemes
    components/          attention/, positional/, norms/, mlp/, moe/, embeddings/, ssm/
    blocks/              pre_norm, post_norm, parallel, hybrid
  data/                  Tokenizers, preprocessing, datasets, packing, mixtures, loader
  training/              Trainer, losses, optimizers, schedulers, checkpointing, callbacks
  distributed/           Process setup, DDP, FSDP, tensor/sequence parallel
  eval/                  Perplexity, lm-evaluation-harness adapter
  logging/               wandb, TensorBoard, console
  metrics/               Throughput/MFU, FLOPs, gradient and activation statistics
  hub.py                 Hugging Face Hub I/O: text, token shards, run checkpoints
  utils/                 Seeding, dtype helpers, profiling

experiments/             One folder per research idea (component + config + notes)
scripts/                 train, train_many, prepare_data, evaluate, export_hf, launch/ (torchrun, SLURM)
tests/                   Component tests, HF parity, checkpoint resume, smoke training
notebooks/               Colab: prepare token shards, train one model per dataset
```

## Setup

Requires Python 3.10 or later.

```bash
pip install -e ".[dev]"            # Core and test tools
pip install -e ".[dev,hf,logging]" # Also Hugging Face libraries and wandb/TensorBoard
```

## Adding a new architecture idea

1. Create `experiments/<idea>/component.py` and register your component with
   `@register("<kind>", "<name>")`. Follow the interface for that kind in
   `src/ptm/models/interfaces.py`.
2. Create `experiments/<idea>/config.yaml`. Start from a base model config and set the
   component `type` to your new name.
3. Add tests in `tests/components/`: output shapes, causality (no future-token leakage),
   and overfitting a single batch.
4. Write the hypothesis, the paper link and the results in `experiments/<idea>/README.md`.

See `experiments/example_diff_attention/` for the layout.

## Roadmap

- [x] **Phase 1, foundation.** Registry, configs, a GPT-2-style model, memmap data,
      single-device trainer, smoke test.
- [ ] **Phase 2, modern components.** RoPE, RMSNorm, SwiGLU, GQA, QK-norm, Llama config.
      (Hugging Face parity test: done for GPT-2.)
- [ ] **Phase 3, scale-out.** FSDP2, MFU and wandb logging, WSD schedule. (DDP and
      exactly resumable checkpoints: done.)
- [ ] **Phase 4, advanced.** MoE, MLA, multi-token prediction, Muon optimizer, evaluation
      harness. (Hugging Face export: done for GPT-2.)
