"""build_model(cfg): assembles a model from registered components."""

from ptm.config import ModelConfig
from ptm.models import blocks, components  # noqa: F401  (importing them registers the components)
from ptm.models.causal_lm import CausalLM
from ptm.models.init import init_gpt2


def build_model(cfg: ModelConfig) -> CausalLM:
    model = CausalLM(cfg)
    init_gpt2(model, cfg.n_layers, cfg.init_std)
    return model
