"""Held-out perplexity and bits per byte, comparable across models with different tokenizers.

Token-level perplexity cannot compare our models: the CPT and CPT->SFT models use the 8k-extended
tokenizer (about 2.3x fewer tokens per Urdu word), the others use Qwen's own. So every model reads the
*same text* with its own tokenizer and we report the total negative log-likelihood normalised by
something every tokenizer shares:

  bits per byte  = total NLL / ln 2 / UTF-8 bytes of the text     (primary metric)
  word perplexity = exp(total NLL / whitespace-separated words)    (same ranking, easier to read)
  token perplexity = exp(total NLL / tokens)                       (only comparable within one tokenizer)

Two kinds of held-out set:
- text sets: plain documents (the CPT pools, decoded back to text). Each document starts after an
  <|endoftext|> (the document separator in pretraining and CPT), so every one of its tokens is predicted.
  Long documents are scored with a sliding window: windows of max_len tokens, each predicting `stride` new
  tokens with at least max_len - stride tokens of context.
- chat sets: the SFT validation conversations in ChatML, scored on the assistant replies only (plus
  <|im_end|>), exactly as during SFT. Base models never saw the template, which this measures too.

Results are kept per document, so differences between two models can get a paired bootstrap interval.
"""
import math

import numpy as np
import torch
from tokenizers import Tokenizer

from urdu_llm.sft.data import IGNORE_INDEX, encode_chat

LN2 = math.log(2)


# --- held-out data --------------------------------------------------------------------------

def load_pool_texts(pools_dir: str, name: str, tokenizer_json: str, max_docs: int | None = None) -> list[str]:
    """Documents of a token pool, decoded with the tokenizer that made it.

    Byte-level BPE is lossless, so this returns the cleaned text exactly (checked on the A1 test pool:
    1,653 of 1,653 documents identical to data/interim). It lets Kaggle evaluate on the private CPT
    dataset without uploading the text a second time.
    """
    tok = Tokenizer.from_file(tokenizer_json)
    ids = np.fromfile(f"{pools_dir}/{name}.bin", dtype=np.uint32)
    starts = np.load(f"{pools_dir}/{name}.idx.npy").astype(np.int64).tolist() + [len(ids)]
    n = len(starts) - 1 if max_docs is None else min(max_docs, len(starts) - 1)
    # every document is followed by one <|endoftext|>, which is not part of the text
    return [tok.decode(ids[starts[i]:starts[i + 1] - 1].tolist(), skip_special_tokens=False) for i in range(n)]


def windows(n: int, max_len: int, stride: int) -> list[tuple[int, int, int]]:
    """Sliding windows over a sequence of n tokens whose first token (the separator) is not predicted.

    Returns (start, end, first_target): the window is tokens[start:end] and it is scored on
    tokens[first_target:end]. Every token 1..n-1 is scored exactly once.
    """
    if not 0 < stride < max_len:      # a window's first token has no context in it, so it is never a target
        raise ValueError("need 0 < stride < max_len")
    out, start, first = [], 0, 1
    while True:
        end = min(start + max_len, n)
        out.append((start, end, first))
        if end == n:
            return out
        first, start = end, start + stride


def text_items(texts: list[str], tokenizer, max_len: int, stride: int) -> tuple[list[dict], dict]:
    """Scoring items (input_ids + labels) for plain documents, plus per-document byte/word/token counts."""
    sep = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    items, counts = [], {"bytes": [], "words": [], "tokens": []}
    for d, text in enumerate(texts):
        seq = [sep] + tokenizer(text, add_special_tokens=False)["input_ids"]
        for start, end, first in windows(len(seq), max_len, stride):
            ids = seq[start:end]
            labels = [IGNORE_INDEX] * (first - start) + seq[first:end]
            items.append({"doc": d, "input_ids": ids, "labels": labels})
        counts["bytes"].append(len(text.encode("utf-8")))
        counts["words"].append(len(text.split()))
        counts["tokens"].append(len(seq) - 1)
    return items, counts


def chat_items(examples: list[dict], tokenizer, system_prompt: str | None) -> tuple[list[dict], dict]:
    """Scoring items for ChatML conversations: replies only, never truncated."""
    items, counts = [], {"bytes": [], "words": [], "tokens": []}
    for d, ex in enumerate(examples):
        enc = encode_chat(tokenizer, ex["messages"], system_prompt)
        items.append({"doc": d, "input_ids": enc["input_ids"], "labels": enc["labels"]})
        replies = [m["content"] for m in ex["messages"] if m["role"] == "assistant"]
        counts["bytes"].append(enc["target_bytes"])
        counts["words"].append(sum(len(r.split()) for r in replies))
        counts["tokens"].append(enc["target_tokens"])
    return items, counts


# --- scoring --------------------------------------------------------------------------------

@torch.no_grad()
def score(model, items: list[dict], n_docs: int, pad_id: int, precision: str, batch_size: int,
          progress=None) -> np.ndarray:
    """Summed NLL (nats) of the labelled tokens, per document."""
    model.eval()
    device = next(model.parameters()).device
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    nll = np.zeros(n_docs, dtype=np.float64)
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["input_ids"]))   # little padding
    for b in range(0, len(order), batch_size):
        batch = [items[i] for i in order[b:b + batch_size]]
        n = max(len(it["input_ids"]) for it in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for r, it in enumerate(batch):
            k = len(it["input_ids"])
            ids[r, :k] = torch.tensor(it["input_ids"])
            labels[r, :k] = torch.tensor(it["labels"])
            mask[r, :k] = 1
        ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(input_ids=ids, attention_mask=mask).logits
        for r, it in enumerate(batch):          # one row at a time: fp32 logits of a batch are large
            loss = torch.nn.functional.cross_entropy(logits[r, :-1].float(), labels[r, 1:],
                                                     ignore_index=IGNORE_INDEX, reduction="sum")
            nll[it["doc"]] += loss.item()
        if progress:
            progress(min(b + batch_size, len(order)), len(order))
    return nll


def summarise(nll: np.ndarray, counts: dict) -> dict:
    total = float(nll.sum())
    n_bytes, n_words, n_tok = (int(np.sum(counts[k])) for k in ("bytes", "words", "tokens"))
    return {"documents": len(nll), "bytes": n_bytes, "words": n_words, "tokens": n_tok,
            "nll_nats": round(total, 3),
            "bpb": round(total / LN2 / n_bytes, 5),
            "word_ppl": round(math.exp(total / n_words), 3) if n_words else None,
            "token_ppl": round(math.exp(total / n_tok), 3),
            "bytes_per_token": round(n_bytes / n_tok, 4)}


def bootstrap_bpb_diff(nll_a, bytes_a, nll_b, bytes_b, n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over documents of bpb(a) - bpb(b); both models scored the same documents."""
    nll_a, nll_b = np.asarray(nll_a), np.asarray(nll_b)
    bytes_a, bytes_b = np.asarray(bytes_a), np.asarray(bytes_b)
    if len(nll_a) != len(nll_b) or not np.array_equal(bytes_a, bytes_b):
        raise ValueError("the two runs did not score the same documents")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll_a), size=(n, len(nll_a)))
    by = bytes_a[idx].sum(1) * LN2
    diff = nll_a[idx].sum(1) / by - nll_b[idx].sum(1) / by
    point = (nll_a.sum() - nll_b.sum()) / (bytes_a.sum() * LN2)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"diff": round(float(point), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "rel": round(float(point / (nll_b.sum() / (bytes_b.sum() * LN2))), 4)}
