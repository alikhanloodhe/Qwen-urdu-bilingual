"""Checks for the Urdu-extended tokenizer (tokenizer/qwen2.5-urdu-8k) and the embedding extension.

Needs Qwen2.5's tokenizer.json in the local Hugging Face cache (or network); skipped otherwise.
"""
import os

import pytest
import torch

from urdu_llm.cpt.vocab import extend_embeddings, freeze_all_but_new_embeddings, load_tokenizer_json

EXT = "tokenizer/qwen2.5-urdu-8k"
URDU = ["یہ اردو متن ہے۔", " پاکستان کی حکومت نے یونیورسٹی کے انتخابات کا اعلان کیا۔",
        "شاعرؔ نے کہا: ’’دل‘‘ — ۱۹۴۷ء میں 2024 کو!", "بِسْمِ اللّٰہ", "ZWNJ: می‌خواہم"]
OTHER = ["Hello world, it's 2024.\n\tTabs and  spaces", "print('x = %d' % 3)  # code", "Ελληνικά 中文 हिन्दी"]


@pytest.fixture(scope="module")
def toks():
    try:
        from huggingface_hub import hf_hub_download
        base = load_tokenizer_json(hf_hub_download("Qwen/Qwen2.5-0.5B", "tokenizer.json"))
    except Exception as e:                      # offline without a cache
        pytest.skip(f"Qwen tokenizer unavailable: {e}")
    return base, load_tokenizer_json(EXT)


def test_round_trip_and_compression(toks):
    base, ext = toks
    for t in URDU + OTHER:
        assert ext.decode(ext.encode(t, add_special_tokens=False).ids) == t
    n_base = sum(len(base.encode(t).ids) for t in URDU)
    n_ext = sum(len(ext.encode(t).ids) for t in URDU)
    assert n_ext < 0.7 * n_base


def test_special_tokens_and_non_urdu_unchanged(toks):
    base, ext = toks
    assert ext.get_vocab_size() == base.get_vocab_size() + 8000
    for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>"]:
        assert ext.token_to_id(t) == base.token_to_id(t)
    for t in OTHER:
        assert ext.encode(t).ids == base.encode(t).ids
    ids = set(ext.get_vocab().values())
    assert ids == set(range(len(ids)))          # contiguous, no collisions


def test_extend_embeddings_mean_init_and_masking(toks):
    base, ext = toks
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    old = model.get_input_embeddings().weight.detach().clone()
    info = extend_embeddings(model, base, ext)
    w = model.get_input_embeddings().weight
    assert info["tied"] and w.shape[0] % 64 == 0 and w.shape[0] >= ext.get_vocab_size()
    assert torch.equal(w[:151665], old[:151665])
    i = ext.token_to_id(ext.encode(" پاکستان").tokens[0])
    pieces = [t.id for t in base.model.tokenize(ext.id_to_token(i))]
    assert i >= 151665 and torch.allclose(w[i], old[pieces].mean(0))
    assert extend_embeddings(model, base, ext)["extended"] is False      # idempotent
    freeze_all_but_new_embeddings(model, 151665)
    x = torch.tensor([ext.encode(" پاکستان ایک ملک ہے").ids])
    model(input_ids=x, labels=x).loss.backward()
    assert w.grad[:151665].abs().sum() == 0 and w.grad[151665:].abs().sum() > 0
    assert all(not p.requires_grad for n, p in model.named_parameters() if "embed_tokens" not in n)
