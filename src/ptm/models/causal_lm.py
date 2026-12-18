"""Generic decoder-only LM: embed -> N blocks -> final norm -> lm_head."""

import torch
from torch import Tensor, nn

from ptm.config import ModelConfig
from ptm.models.components.embeddings.token import TokenEmbedding
from ptm.registry import build
from ptm.training.losses import cross_entropy


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = TokenEmbedding(cfg.vocab_size, d, tie=cfg.tie_embeddings)
        self.pos = build("positional", cfg.positional, block_size=cfg.block_size, d_model=d)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            build("block", {"type": cfg.block}, d_model=d, attention=cfg.attention, mlp=cfg.mlp,
                  norm=cfg.norm, bias=cfg.bias, dropout=cfg.dropout)
            for _ in range(cfg.n_layers))
        self.norm = build("norm", cfg.norm, d_model=d, bias=cfg.bias)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        T = idx.size(1)
        if T > self.cfg.block_size:
            raise ValueError(f"sequence of {T} tokens is longer than block_size {self.cfg.block_size}")
        positions = torch.arange(T, device=idx.device)
        x = self.embed(idx)
        if (p := self.pos.embed(positions)) is not None:
            x = x + p
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, self.pos, positions)
        logits = self.embed.logits(self.norm(x))
        return logits, None if targets is None else cross_entropy(logits, targets)

    def num_params(self) -> int:
        """Parameter count, with tied weights counted once."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx: Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None) -> Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return idx
