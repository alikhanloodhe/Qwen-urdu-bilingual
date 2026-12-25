"""Checks for SFT encoding: only assistant replies (and their <|im_end|>) are trained on.

Needs Qwen2.5's tokenizer in the local Hugging Face cache (or network); skipped otherwise.
"""
import pytest
import torch

from urdu_llm.sft.data import IGNORE_INDEX, PadCollator, SFTDataset, encode_chat, script_lang

SYSTEM = "You are a helpful assistant."


@pytest.fixture(scope="module", params=["Qwen/Qwen2.5-0.5B", "tokenizer/qwen2.5-urdu-8k"])
def tok(request):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(request.param)
    except Exception as e:                      # offline without a cache
        pytest.skip(f"tokenizer unavailable: {e}")


def supervised_text(tok, enc):
    return tok.decode([i for i, l in zip(enc["input_ids"], enc["labels"]) if l != IGNORE_INDEX])


def test_only_reply_and_im_end_are_labelled(tok):
    msgs = [{"role": "user", "content": "پاکستان کا دارالحکومت کیا ہے؟"},
            {"role": "assistant", "content": "پاکستان کا دارالحکومت اسلام آباد ہے۔"}]
    enc = encode_chat(tok, msgs, SYSTEM)
    assert supervised_text(tok, enc) == "پاکستان کا دارالحکومت اسلام آباد ہے۔<|im_end|>"
    # the ids are exactly what the prompt + reply look like at inference time
    full = tok.apply_chat_template([{"role": "system", "content": SYSTEM}] + msgs, tokenize=False)
    assert tok.decode(enc["input_ids"]) == full
    prompt = tok.apply_chat_template([{"role": "system", "content": SYSTEM}] + msgs[:1], tokenize=False,
                                     add_generation_prompt=True)
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    assert enc["input_ids"][:n_prompt] == tok(prompt, add_special_tokens=False)["input_ids"]
    assert all(l == IGNORE_INDEX for l in enc["labels"][:n_prompt])
    assert enc["target_bytes"] == len(msgs[1]["content"].encode("utf-8"))


def test_multi_turn_labels_every_assistant_turn(tok):
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Translate 'book' into Urdu."}, {"role": "assistant", "content": "کتاب"}]
    enc = encode_chat(tok, msgs, None)
    assert supervised_text(tok, enc) == "Hello!<|im_end|>کتاب<|im_end|>"
    assert "Translate" not in supervised_text(tok, enc)


def test_dataset_drops_too_long_and_collator_pads(tok):
    short = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    long = {"messages": [{"role": "user", "content": "word " * 400}, {"role": "assistant", "content": "ok"}]}
    ds = SFTDataset([short, long, short], tok, SYSTEM, max_len=128)
    assert len(ds) == 2 and ds.dropped == 1
    batch = PadCollator(tok.pad_token_id)([ds[0], {"input_ids": ds[0]["input_ids"][:5],
                                                   "labels": ds[0]["labels"][:5]}])
    assert batch["input_ids"].shape[1] % 8 == 0
    assert batch["attention_mask"][1].sum() == 5
    assert (batch["labels"][1, 5:] == IGNORE_INDEX).all()
    assert batch["input_ids"].dtype == torch.long


def test_script_lang():
    assert script_lang("یہ اردو ہے") == "ur"
    assert script_lang("This is English") == "en"
    assert script_lang("12345 !!") is None
    assert script_lang("Answer: 3 روپے کی قیمت ہے") == "ur"
