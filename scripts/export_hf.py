"""Convert a checkpoint to Hugging Face format.

  python scripts/export_hf.py runs/NAME/latest.pt hf/NAME
  python scripts/export_hf.py hf://OWNER/RUN_REPO hf/NAME      # a run pushed with train.hub

Writes a GPT2LMHeadModel and the gpt2 tokenizer, so tools such as
lm-evaluation-harness can load the folder (--model hf
--model_args pretrained=hf/NAME). Only GPT-2-shaped models convert: mha
attention, learned positions, layernorm, gelu_mlp and tied embeddings.
A finished run with train.hub set already has this folder on the Hub, under hf/.
"""

import argparse

import torch
from omegaconf import OmegaConf

from ptm.hub import checkpoint_path
from ptm.models.hf_gpt2 import save_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", help="latest.pt, or hf://OWNER/RUN_REPO")
    parser.add_argument("out")
    args = parser.parse_args()

    path = checkpoint_path(args.checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = OmegaConf.to_container(OmegaConf.create(state["config"]).model)
    try:
        save_pretrained(state["model"], model_cfg, args.out)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"wrote {args.out} (step {state['step']})")


if __name__ == "__main__":
    main()
