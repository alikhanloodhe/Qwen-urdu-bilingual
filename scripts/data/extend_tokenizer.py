"""Extend Qwen2.5's byte-level BPE with Urdu tokens by continuing BPE training on our Urdu train text.

Qwen's own normalizer (NFC) and pre-tokenizer split the text into pieces; each Urdu piece is
encoded with Qwen's unchanged BPE, and new merges are learned greedily on top of those tokens.
Appending these merges after Qwen's 151,387 merges therefore leaves every non-Urdu encoding as it
was, and every new merge actually fires. (Appending the Assignment 1 tokenizer's merges would not:
they were learned on raw bytes with a different pre-tokenizer, so most would never match Qwen's
segmentation.)

Only train splits are read (never val/test). Merges are saved in learning order with their
corpus counts, so a tokenizer of any size up to --max-new is a prefix of one run.

  python scripts/data/extend_tokenizer.py --max-new 32000 --out outputs/tokenizer/urdu_merges.json
  python scripts/data/extend_tokenizer.py --build outputs/tokenizer/urdu_merges.json --new 16000 \
      --out tokenizer/qwen2.5-urdu-16k
"""
import argparse
import collections
import copy
import heapq
import json
import multiprocessing as mp
import os
import shutil
import time

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from urdu_llm.data.io import read_jsonl

BASE = "Qwen/Qwen2.5-0.5B"
# Byte-level form of UTF-8 lead bytes 0xD8-0xDB, which start U+0600-U+06FF (Arabic script).
ARABIC_LEADS = set("ØÙÚÛ")

_tok = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init(path):
    global _tok
    _tok = Tokenizer.from_file(path)


def _count_pieces(texts):
    c = collections.Counter()
    for t in texts:
        for piece, _ in _tok.pre_tokenizer.pre_tokenize_str(_tok.normalizer.normalize_str(t)):
            if ARABIC_LEADS.intersection(piece):
                c[piece] += 1
    return c


def count_pieces(tok_path, files, workers):
    texts = [r["text"] for f in files for r in read_jsonl(f)]
    log(f"{len(texts):,} train documents")
    chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
    total = collections.Counter()
    with mp.Pool(workers, initializer=_init, initargs=(tok_path,)) as pool:
        for c in pool.imap_unordered(_count_pieces, chunks):
            total.update(c)
    return total


def learn_merges(words, freqs, vocab, max_new):
    """Greedy BPE on top of existing token sequences. Returns [(a, b, count, is_new)]."""
    pairs = collections.Counter()
    where = collections.defaultdict(set)
    for i, w in enumerate(words):
        for p in zip(w, w[1:]):
            pairs[p] += freqs[i]
            where[p].add(i)
    heap = [(-c, p) for p, c in pairs.items()]
    heapq.heapify(heap)
    merges, n_new, known = [], 0, set(vocab)
    while n_new < max_new and heap:
        negc, p = heapq.heappop(heap)
        if pairs.get(p, 0) != -negc or -negc <= 0:
            continue                                  # stale heap entry
        a, b = p
        ab = a + b
        is_new = ab not in known
        known.add(ab)
        merges.append((a, b, -negc, is_new))
        n_new += is_new
        changed = set()
        for i in list(where[p]):
            w, f = words[i], freqs[i]
            for q in zip(w, w[1:]):
                pairs[q] -= f
                changed.add(q)
            out, j = [], 0
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b:
                    out.append(ab); j += 2
                else:
                    out.append(w[j]); j += 1
            words[i] = out
            for q in zip(out, out[1:]):
                pairs[q] += f
                where[q].add(i)
                changed.add(q)
        del where[p]
        pairs.pop(p, None)
        for q in changed:
            if pairs.get(q, 0) > 0:
                heapq.heappush(heap, (-pairs[q], q))
        if len(merges) % 2000 == 0:
            log(f"{len(merges):,} merges, {n_new:,} new tokens, last count {-negc:,}")
    return merges


def build(base_dir, merges_file, n_new, out_dir):
    spec = json.load(open(merges_file))
    tj = json.load(open(os.path.join(base_dir, "tokenizer.json")))
    model = tj["model"]
    # The `tokenizers` library assumes BPE ids are contiguous and re-numbers added tokens that are
    # missing from the BPE vocab, so new ids above Qwen's 22 special tokens (151643-151664) would
    # collide with them. Listing the special tokens in the BPE vocab at their own ids closes the gap.
    for t in tj["added_tokens"]:
        model["vocab"][t["content"]] = t["id"]
    next_id = max(t["id"] for t in tj["added_tokens"]) + 1    # 151665: after the 22 special tokens
    first_new = next_id
    added = 0
    for a, b, _count, is_new in spec["merges"]:
        if is_new and added == n_new:
            break
        model["merges"].append(f"{a} {b}" if isinstance(model["merges"][0], str) else [a, b])
        if is_new:
            model["vocab"][a + b] = next_id
            next_id += 1
            added += 1
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)
    for name in ("tokenizer_config.json", "generation_config.json"):
        shutil.copy(os.path.join(base_dir, name), out_dir)
    info = {"base": BASE, "base_revision": spec["base_revision"], "merges_file": merges_file,
            "new_tokens": added, "new_id_range": [first_new, next_id - 1], "vocab_size": next_id,
            "source_files": spec["files"]}
    json.dump(info, open(os.path.join(out_dir, "extension_info.json"), "w"), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=["data/interim/urdu/train.jsonl"])
    ap.add_argument("--max-new", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--build", metavar="MERGES_JSON", help="build a tokenizer from saved merges")
    ap.add_argument("--new", type=int, help="number of new tokens to keep (with --build)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base_dir = snapshot_download(BASE, allow_patterns=["tokenizer*.json", "generation_config.json"])
    if args.build:
        print(json.dumps(build(base_dir, args.build, args.new, args.out), indent=1))
        return
    tok_path = os.path.join(base_dir, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    pieces = count_pieces(tok_path, args.files, args.workers)
    log(f"{len(pieces):,} distinct Urdu pieces, {sum(pieces.values()):,} occurrences")
    keys = list(pieces)
    words = [[t.value for t in tok.model.tokenize(k)] for k in keys]
    freqs = [pieces[k] for k in keys]
    base_tokens = sum(len(w) * f for w, f in zip(words, freqs))
    log(f"Urdu piece tokens under Qwen: {base_tokens:,}")
    merges = learn_merges(words, freqs, tok.get_vocab(), args.max_new)
    out = {"base": BASE, "base_revision": os.path.basename(base_dir), "files": args.files,
           "distinct_pieces": len(keys), "piece_occurrences": sum(freqs),
           "base_piece_tokens": base_tokens, "merges": merges}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False)
    log(f"saved {len(merges):,} merges ({sum(m[3] for m in merges):,} new tokens) -> {args.out}")


if __name__ == "__main__":
    main()
