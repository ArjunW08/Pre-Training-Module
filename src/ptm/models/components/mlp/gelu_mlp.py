"""Standard GELU MLP."""

from torch import Tensor, nn

from ptm.models.interfaces import MLP, residual_projection
from ptm.registry import register


@register("mlp", "gelu_mlp")
class GeluMLP(MLP):
    def __init__(self, d_model: int, hidden_mult: int = 4, bias: bool = True, dropout: float = 0.0,
                 approximate: str = "tanh"):
        super().__init__()
        self.up = nn.Linear(d_model, hidden_mult * d_model, bias=bias)
        self.act = nn.GELU(approximate=approximate)
        self.down = residual_projection(nn.Linear(hidden_mult * d_model, d_model, bias=bias))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.down(self.act(self.up(x))))
