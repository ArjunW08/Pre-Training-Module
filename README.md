# Pre-Training-Module

A modular PyTorch library for pre-training LLMs and testing new architecture research.

Models are built from small, swappable components: attention, positional encoding,
normalization, MLP/MoE and block layout. A YAML config chooses which components to use.
To try a new idea, you write one new component, register it, and change one line in a
config. You do not change the model or the trainer.

> **Status:** Skeleton only. Every module is a placeholder with a docstring that says
> what belongs in it. The implementations are in progress.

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
  utils/                 Seeding, dtype helpers, profiling

experiments/             One folder per research idea (component + config + notes)
scripts/                 train, prepare_data, evaluate, export_hf, launch/ (torchrun, SLURM)
tests/                   Component tests, HF parity, checkpoint resume, smoke training
notebooks/               Run analysis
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

- [ ] **Phase 1, foundation.** Registry, configs, a GPT-2-style model, memmap data,
      single-device trainer, smoke test.
- [ ] **Phase 2, modern components.** RoPE, RMSNorm, SwiGLU, GQA, QK-norm, Llama config,
      Hugging Face parity test.
- [ ] **Phase 3, scale-out.** DDP and FSDP2, resumable checkpoints, MFU and wandb logging,
      WSD schedule.
- [ ] **Phase 4, advanced.** MoE, MLA, multi-token prediction, Muon optimizer, evaluation
      harness, Hugging Face export.
