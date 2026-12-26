"""Entry point: evaluate a checkpoint.

  python scripts/evaluate.py runs/NAME/latest.pt data/edu4/oxtract
  python scripts/evaluate.py runs/NAME/latest.pt data/heldout_math --split all
  python scripts/evaluate.py hf://OWNER/RUN_REPO hf://datasets/OWNER/TOKENS/oxtract

Prints the mean loss and perplexity, as one JSON line, over a prepared data
folder: its validation shard (default) or every shard (--split all, for
held-out sets prepared on their own). The checkpoint may be a run repo pushed
with train.hub, and the data a token folder on the Hub (only the shards needed
are downloaded, to --data-dir). The model's config is read from the checkpoint.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ptm import hub
from ptm.config import ModelConfig
from ptm.data.datasets.memmap_dataset import MemmapDataset, load_splits, load_val
from ptm.data.loader import ShardLoader
from ptm.distributed.setup import pick_device
from ptm.eval.perplexity import evaluate_loss
from ptm.models.builder import build_model
from ptm.training import checkpoint
from ptm.utils.dtype import autocast, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", help="latest.pt, or hf://OWNER/RUN_REPO")
    parser.add_argument("data", help="prepared folder, or hf://datasets/OWNER/NAME/FOLDER")
    parser.add_argument("--split", choices=["val", "all"], default="val")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, help="default: every full batch")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default="data/eval", help="where hf:// data is downloaded")
    args = parser.parse_args()

    path = hub.checkpoint_path(args.checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**OmegaConf.to_container(OmegaConf.create(state["config"]).model))
    device = pick_device(args.device)
    model = build_model(model_cfg)
    checkpoint.load(path, model)
    model.to(device)

    folder = args.data
    if hub.is_hub(folder):
        hp = hub.parse(folder)
        folder = hub.fetch_dataset(folder, Path(args.data_dir) / hp.repo_id.replace("/", "__") / hp.path,
                                   split=args.split)
    if args.split == "val":
        data, _ = load_val(folder, model_cfg.block_size)
    else:
        train, val, _ = load_splits(folder, model_cfg.block_size)
        data = MemmapDataset(val.files + train.files, model_cfg.block_size)
    loader = ShardLoader(data, args.batch_size, device=device)
    batches = args.batches or loader.batches_per_epoch()
    dtype = resolve("auto", device)
    loss = evaluate_loss(model, loader, batches, lambda: autocast(device, dtype)).item()
    print(json.dumps({"checkpoint": args.checkpoint, "step": state["step"], "data": args.data,
                      "split": args.split, "tokens": batches * args.batch_size * model_cfg.block_size,
                      "loss": round(loss, 4), "perplexity": round(math.exp(loss), 2)}))


if __name__ == "__main__":
    main()
