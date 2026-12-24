"""Vocabulary extension for Qwen2.5 and tokenizer-independent evaluation (bits per byte).

`extend_embeddings` grows the (tied) embedding matrix to the extended tokenizer's size. Each new
token's row starts as the mean of the rows of the Qwen tokens it is made of, so its input meaning
and output logit start close to what the model already knows for that character sequence.

`freeze_all_but_new_embeddings` is the first CPT stage: only the new rows learn (the gradient of
the original rows is masked to zero), so the base model, including its English, is untouched.
"""
import os

import numpy as np
import torch
from tokenizers import Tokenizer

from urdu_llm.data.mix import PoolBlockDataset


def load_tokenizer_json(path_or_dir: str) -> Tokenizer:
    path = os.path.join(path_or_dir, "tokenizer.json") if os.path.isdir(path_or_dir) else path_or_dir
    return Tokenizer.from_file(path)


@torch.no_grad()
def extend_embeddings(model, base_tok: Tokenizer, new_tok: Tokenizer, pad_to: int = 64) -> dict:
    """Resize to new_tok's vocabulary and mean-initialise the new rows. No-op if already extended."""
    n_base, n_new = base_tok.get_vocab_size(), new_tok.get_vocab_size()
    if getattr(model.config, "urdu_vocab_extended_from", None) is not None:
        return {"extended": False, "reason": "model already extended", "vocab_size": n_new}
    old = model.get_input_embeddings().weight.detach().clone()
    model.resize_token_embeddings(n_new, pad_to_multiple_of=pad_to, mean_resizing=False)
    emb = model.get_input_embeddings().weight
    emb[:n_base] = old[:n_base]
    pieces_per_token = []
    for i in range(n_base, n_new):
        ids = [t.id for t in base_tok.model.tokenize(new_tok.id_to_token(i))]
        emb[i] = old[ids].mean(0)
        pieces_per_token.append(len(ids))
    emb[n_new:] = old[:n_base].mean(0)                 # unused padding rows
    out = model.get_output_embeddings()
    tied = out is not None and out.weight.data_ptr() == emb.data_ptr()
    if not tied and out is not None:
        out.weight[:n_new] = emb[:n_new]
    model.config.urdu_vocab_extended_from = n_base
    return {"extended": True, "base_vocab": n_base, "new_vocab": n_new, "matrix_rows": emb.shape[0],
            "tied": tied, "mean_pieces_per_new_token": float(np.mean(pieces_per_token))}


def freeze_all_but_new_embeddings(model, n_base: int) -> int:
    """Train only embedding rows >= n_base. Returns the number of trainable values."""
    for p in model.parameters():
        p.requires_grad_(False)
    w = model.get_input_embeddings().weight
    w.requires_grad_(True)
    mask = torch.zeros(w.shape[0], 1)
    mask[n_base:] = 1.0
    w.register_hook(lambda g: g * mask.to(device=g.device, dtype=g.dtype))
    return int((w.shape[0] - n_base) * w.shape[1])


def bytes_per_predicted_token(pools_dir: str, name: str, seq_len: int, n_blocks: int,
                              tok: Tokenizer) -> float:
    """UTF-8 bytes per predicted token in the first n_blocks of an eval pool.

    In byte-level BPE every character of a token string stands for one byte, so a token's byte
    length is its string length; special tokens (the <|endoftext|> separators) carry no text.
    Eval loss is the mean over tokens 1..seq_len-1 of each block, so those are the ones counted.
    """
    special = set(tok.get_added_tokens_decoder())          # ids of <|endoftext|>, <|im_start|>, ...
    lengths = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for s, i in tok.get_vocab().items():
        lengths[i] = 0 if i in special else len(s)
    ds = PoolBlockDataset(pools_dir, name, seq_len, n_blocks)
    n_bytes = n_tok = 0
    for b in range(len(ds)):
        x = np.asarray(ds[b])[1:]
        n_bytes += int(lengths[x].sum())
        n_tok += len(x)
    return n_bytes / n_tok
