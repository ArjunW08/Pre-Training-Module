"""Token embedding and optional weight tying with lm_head."""

from torch import Tensor, nn

from ptm.registry import register


@register("embedding", "token")
class TokenEmbedding(nn.Module):
    """Token embedding plus the output projection to vocabulary logits.

    With tie=True the output projection reuses the embedding matrix, so the
    two share one set of weights (GPT-2 does this).
    """

    def __init__(self, vocab_size: int, d_model: int, tie: bool = True):
        super().__init__()
        self.weight = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie:
            self.lm_head.weight = self.weight.weight

    def forward(self, idx: Tensor) -> Tensor:
        return self.weight(idx)

    def logits(self, x: Tensor) -> Tensor:
        return self.lm_head(x)
