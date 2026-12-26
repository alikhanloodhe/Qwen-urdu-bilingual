"""Checks for the held-out perplexity / bits-per-byte evaluation."""
import math

import numpy as np
import pytest

from urdu_llm.eval.ppl import IGNORE_INDEX, bootstrap_bpb_diff, summarise, text_items, windows


@pytest.mark.parametrize("n,max_len,stride", [(2, 8, 4), (8, 8, 4), (9, 8, 4), (1000, 64, 32), (1000, 64, 63),
                                              (101, 10, 3)])
def test_windows_score_every_token_once_with_enough_context(n, max_len, stride):
    seen = []
    for start, end, first in windows(n, max_len, stride):
        assert 0 <= start < first <= end <= n and end - start <= max_len
        if start > 0:                                   # later windows keep >= max_len - stride context
            assert first - start >= max_len - stride
        seen += range(first, end)
    assert seen == list(range(1, n))


def test_windows_reject_stride_without_context():
    with pytest.raises(ValueError):
        windows(100, 64, 64)


@pytest.fixture(scope="module", params=["Qwen/Qwen2.5-0.5B", "tokenizer/qwen2.5-urdu-8k"])
def tok(request):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(request.param)
    except Exception as e:                      # offline without a cache
        pytest.skip(f"tokenizer unavailable: {e}")


def test_text_items_label_each_document_token_once(tok):
    texts = ["پاکستان کا دارالحکومت اسلام آباد ہے۔ " * 40, "A short English document."]
    items, counts = text_items(texts, tok, max_len=32, stride=16)
    for d, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        labelled = [l for it in items if it["doc"] == d for l in it["labels"] if l != IGNORE_INDEX]
        assert labelled == ids                         # every token, in order, once
        assert counts["tokens"][d] == len(ids)
        assert counts["bytes"][d] == len(text.encode("utf-8"))
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    for d in range(len(texts)):                       # each document's first window starts at the separator
        assert next(it for it in items if it["doc"] == d)["input_ids"][0] == sep
    assert all(len(it["input_ids"]) <= 32 and len(it["input_ids"]) == len(it["labels"]) for it in items)


def test_summarise_and_bootstrap():
    nll = np.array([10.0, 20.0, 30.0])
    counts = {"bytes": [10, 20, 30], "words": [2, 4, 6], "tokens": [5, 10, 15]}
    s = summarise(nll, counts)
    assert s["bpb"] == pytest.approx(60 / math.log(2) / 60, abs=1e-5)
    assert s["word_ppl"] == pytest.approx(math.exp(60 / 12), rel=1e-3)
    r = bootstrap_bpb_diff(nll, counts["bytes"], nll * 1.1, counts["bytes"], n=200)
    assert r["diff"] < 0 and r["ci95"][1] < 0 and r["rel"] == pytest.approx(-1 / 11, abs=1e-3)
    with pytest.raises(ValueError):
        bootstrap_bpb_diff(nll, [1, 2, 3], nll, [1, 2, 4])
