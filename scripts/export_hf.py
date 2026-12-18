"""Convert a checkpoint to Hugging Face format.

  python scripts/export_hf.py runs/NAME/latest.pt hf/NAME

Writes a GPT2LMHeadModel and the gpt2 tokenizer, so tools such as
lm-evaluation-harness can load the folder (--model hf
--model_args pretrained=hf/NAME). Only GPT-2-shaped models convert: mha
attention, learned positions, layernorm, gelu_mlp and tied embeddings.
"""

import argparse

import torch
from omegaconf import OmegaConf
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from ptm.models.hf_gpt2 import HF_VOCAB, to_hf

GPT2_SHAPE = {"block": "pre_norm", "attention": "mha", "positional": "learned", "norm": "layernorm",
              "mlp": "gelu_mlp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    m = OmegaConf.create(state["config"]).model
    shape = {k: m[k] if k == "block" else m[k]["type"] for k in GPT2_SHAPE}
    if shape != GPT2_SHAPE or not m.tie_embeddings or not m.bias:
        raise SystemExit(f"not a GPT-2-shaped model: {shape}")
    config = GPT2Config(vocab_size=HF_VOCAB, n_positions=m.block_size, n_embd=m.d_model,
                        n_layer=m.n_layers, n_head=m.attention.n_heads,
                        layer_norm_epsilon=m.norm.get("eps", 1e-5), activation_function="gelu_new",
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(config)
    missing, unexpected = model.load_state_dict(to_hf(state["model"]), strict=False)
    if unexpected or any(".attn.bias" not in k and ".attn.masked_bias" not in k for k in missing):
        raise SystemExit(f"weights did not match: missing {missing}, unexpected {unexpected}")
    model.save_pretrained(args.out)
    GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(args.out)
    print(f"wrote {args.out} (step {state['step']})")


if __name__ == "__main__":
    main()
