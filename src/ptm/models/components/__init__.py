"""Swappable building blocks for transformer models. Importing this registers them."""

from ptm.models.components.attention import mha  # noqa: F401
from ptm.models.components.embeddings import token  # noqa: F401
from ptm.models.components.mlp import gelu_mlp  # noqa: F401
from ptm.models.components.norms import layernorm  # noqa: F401
from ptm.models.components.positional import learned  # noqa: F401
