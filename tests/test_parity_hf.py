"""Reference architectures match Hugging Face logits.

Needs the `hf` extra and downloads the gpt2 weights (about 550 MB) once.
"""

import pytest
import torch

from ptm.config import load_config
from ptm.models.builder import build_model
from ptm.models.hf_gpt2 import from_hf, to_hf

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf_gpt2():
    try:
        return transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
    except OSError as error:
        pytest.skip(f"gpt2 weights not available: {error}")


def gpt2_config(vocab_size):
    return load_config("configs/experiments/gpt2_124m_fineweb_edu.yaml", [f"model.vocab_size={vocab_size}"]).model


@pytest.mark.parametrize("vocab_size", [50257, 50304])
def test_logits_match_hugging_face(hf_gpt2, vocab_size):
    model = build_model(gpt2_config(vocab_size)).eval()
    model.load_state_dict(from_hf(hf_gpt2.state_dict(), vocab_size))
    idx = torch.randint(0, 50257, (2, 64), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = hf_gpt2(idx).logits
    torch.testing.assert_close(ours[..., :50257], theirs, atol=1e-4, rtol=1e-4)


def test_round_trip_to_hugging_face(hf_gpt2):
    model = build_model(gpt2_config(50304))
    model.load_state_dict(from_hf(hf_gpt2.state_dict(), 50304))
    exported = to_hf(model.state_dict())
    missing, unexpected = hf_gpt2.load_state_dict(exported, strict=False)
    assert not unexpected
    assert all(".attn.bias" in name or ".attn.masked_bias" in name for name in missing)


def test_greedy_text_matches_hugging_face(hf_gpt2):
    import tiktoken

    model = build_model(gpt2_config(50257)).eval()
    model.load_state_dict(from_hf(hf_gpt2.state_dict(), 50257))
    prompt = torch.tensor([tiktoken.get_encoding("gpt2").encode("The capital of France is")])
    ours = model.generate(prompt, 12, top_k=1)
    theirs = hf_gpt2.generate(prompt, max_new_tokens=12, do_sample=False, pad_token_id=50256)
    assert ours.tolist() == theirs.tolist()
