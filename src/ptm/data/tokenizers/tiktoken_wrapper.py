"""tiktoken tokenizer wrapper."""

import tiktoken

from ptm.registry import register


@register("tokenizer", "tiktoken")
class TiktokenTokenizer:
    """GPT-2's BPE by default. The end-of-text token (50256 for gpt2) separates documents."""

    def __init__(self, name: str = "gpt2"):
        self.name = name
        self.enc = tiktoken.get_encoding(name)
        self.eot = self.enc.eot_token
        self.vocab_size = self.enc.n_vocab

    def encode(self, text: str) -> list[int]:
        """Token ids of text; special-token strings in the text are encoded as plain text."""
        return self.enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)
