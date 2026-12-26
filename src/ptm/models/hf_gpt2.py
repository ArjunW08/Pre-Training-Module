"""Weight conversion between this library's GPT-2 and Hugging Face's GPT2LMHeadModel.

Hugging Face stores GPT-2's linear layers as Conv1D, whose weight is the
transpose of nn.Linear's, so those four weights are transposed both ways.
"""

import torch
from torch import Tensor

HF_VOCAB = 50257
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
LAYER_NAMES = {"ln_1": "norm1", "attn.c_attn": "attn.qkv", "attn.c_proj": "attn.proj",
               "ln_2": "norm2", "mlp.c_fc": "mlp.up", "mlp.c_proj": "mlp.down"}


def _hf_to_ours(name: str) -> str | None:
    if name in ("transformer.wte.weight", "lm_head.weight"):
        return "embed.weight.weight" if name.startswith("transformer") else None  # tied
    if name == "transformer.wpe.weight":
        return "pos.weight.weight"
    if name.startswith("transformer.ln_f."):
        return "norm." + name.rsplit(".", 1)[1]
    if name.startswith("transformer.h."):
        _, _, layer, rest = name.split(".", 3)
        part, param = rest.rsplit(".", 1)
        if part in LAYER_NAMES:
            return f"blocks.{layer}.{LAYER_NAMES[part]}.{param}"
    return None  # attention-mask buffers in older checkpoints


def from_hf(hf_state: dict[str, Tensor], vocab_size: int) -> dict[str, Tensor]:
    """Our state dict from a Hugging Face GPT-2 state dict, padding the vocabulary if needed."""
    ours = {}
    for name, value in hf_state.items():
        target = _hf_to_ours(name)
        if target is None:
            continue
        value = value.t() if name.endswith(TRANSPOSED) else value
        if target == "embed.weight.weight" and vocab_size > value.size(0):
            value = torch.cat([value, value.new_zeros(vocab_size - value.size(0), value.size(1))])
        ours[target] = value.contiguous()
    ours["embed.lm_head.weight"] = ours["embed.weight.weight"]
    return ours


def to_hf(our_state: dict[str, Tensor]) -> dict[str, Tensor]:
    """A Hugging Face GPT-2 state dict from ours; padded vocabulary rows are dropped."""
    reverse = {v: k for k, v in LAYER_NAMES.items()}
    hf = {}
    for name, value in our_state.items():
        name = name.removeprefix("_orig_mod.").removeprefix("module.")
        if name == "embed.weight.weight":
            hf["transformer.wte.weight"] = hf["lm_head.weight"] = value[:HF_VOCAB]
        elif name == "pos.weight.weight":
            hf["transformer.wpe.weight"] = value
        elif name.startswith("norm."):
            hf["transformer.ln_f." + name.split(".")[1]] = value
        elif name.startswith("blocks."):
            _, layer, rest = name.split(".", 2)
            part, param = rest.rsplit(".", 1)
            target = f"transformer.h.{layer}.{reverse[part]}.{param}"
            hf[target] = value.t() if target.endswith(TRANSPOSED) else value
    return {k: v.contiguous() for k, v in hf.items()}


GPT2_SHAPE = {"block": "pre_norm", "attention": "mha", "positional": "learned", "norm": "layernorm",
              "mlp": "gelu_mlp"}


def save_pretrained(our_state: dict[str, Tensor], model_cfg: dict, out: str) -> None:
    """Write our GPT-2 as a Hugging Face GPT2LMHeadModel folder, with the gpt2 tokenizer.

    model_cfg is the model section of the config, as a dict. Only GPT-2-shaped models
    convert: mha attention, learned positions, layernorm, gelu_mlp and tied embeddings.
    """
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

    m = model_cfg
    shape = {k: m[k] if k == "block" else m[k]["type"] for k in GPT2_SHAPE}
    if shape != GPT2_SHAPE or not m["tie_embeddings"] or not m["bias"]:
        raise ValueError(f"not a GPT-2-shaped model: {shape}")
    config = GPT2Config(vocab_size=HF_VOCAB, n_positions=m["block_size"], n_embd=m["d_model"],
                        n_layer=m["n_layers"], n_head=m["attention"]["n_heads"],
                        layer_norm_epsilon=m["norm"].get("eps", 1e-5), activation_function="gelu_new",
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(config)
    state = to_hf({k: v.detach().cpu() for k, v in our_state.items()})
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(".attn.bias" not in k and ".attn.masked_bias" not in k for k in missing):
        raise ValueError(f"weights did not match: missing {missing}, unexpected {unexpected}")
    model.save_pretrained(out)
    GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(out)
