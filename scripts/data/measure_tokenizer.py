"""Measure extended tokenizers of several sizes against Qwen2.5's own (held-out text only).

Reports tokens per whitespace word (the Assignment 1 metric), bytes per token, whether English
without Arabic script encodes exactly as before, round trips, and how often the rarest new token occurs in Urdu train.

  python scripts/data/measure_tokenizer.py --merges outputs/tokenizer/urdu_merges.json \
      --sizes 0 2000 4000 8000 12000 16000 24000 32000 --out outputs/tokenizer/measurements.json
"""
import argparse
import json
import os
import tempfile

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from urdu_llm.data.io import read_jsonl

import importlib.util
_spec = importlib.util.spec_from_file_location("ext", os.path.join(os.path.dirname(__file__), "extend_tokenizer.py"))
ext = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ext)


def eot_docs(path):
    docs = [d.strip("\n") for d in open(path, encoding="utf-8").read().split("<|endoftext|>")]
    return [d for d in docs if d.split()]


def stats(tok, docs, check=False):
    toks = sum(len(e.ids) for e in tok.encode_batch(docs, add_special_tokens=False))
    words = sum(len(d.split()) for d in docs)
    nbytes = sum(len(d.encode("utf-8")) for d in docs)
    ok = None
    if check:
        ok = all(tok.decode(e.ids) == d for e, d in zip(tok.encode_batch(docs, add_special_tokens=False), docs))
    return {"tokens": toks, "tokens_per_word": toks / words, "bytes_per_token": nbytes / toks, "round_trip": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merges", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--a1-test", default="data/raw/a1_corpus/test.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base_dir = snapshot_download(ext.BASE, allow_patterns=["tokenizer*.json", "generation_config.json"])
    sets = {
        "a1_test_raw": eot_docs(args.a1_test),
        "ur_a1_val": [r["text"] for r in read_jsonl("data/interim/urdu/val.jsonl") if r["source"] == "a1_corpus"],
        "ur_fw2_val": [r["text"] for r in read_jsonl("data/interim/urdu/val.jsonl") if r["source"] != "a1_corpus"],
        "en_fwedu_val": [r["text"] for r in read_jsonl("data/interim/english/val.jsonl")],
    }
    spec = json.load(open(args.merges))
    new_counts = [m[2] for m in spec["merges"] if m[3]]
    base = Tokenizer.from_file(os.path.join(base_dir, "tokenizer.json"))
    en_base = [e.ids for e in base.encode_batch(sets["en_fwedu_val"], add_special_tokens=False)]
    results = []
    for n in args.sizes:
        if n == 0:
            tok = base
        else:
            d = tempfile.mkdtemp()
            ext.build(base_dir, args.merges, n, d)
            tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        row = {"new_tokens": n, "vocab_size": tok.get_vocab_size(with_added_tokens=True),
               "rarest_new_token_train_count": new_counts[n - 1] if n else None}
        for name, docs in sets.items():
            row[name] = stats(tok, docs, check=name in ("a1_test_raw", "ur_fw2_val"))
        en_new = [e.ids for e in tok.encode_batch(sets["en_fwedu_val"], add_special_tokens=False)]
        changed = [i for i, (x, y) in enumerate(zip(en_base, en_new)) if x != y]
        # Only English documents that quote Arabic-script text may change.
        row["english_identical"] = all(any("\u0600" <= c <= "\u06ff" for c in sets["en_fwedu_val"][i]) for i in changed)
        row["english_docs_changed"] = len(changed)
        results.append(row)
        print(f"{n:>6} new | A1 test {row['a1_test_raw']['tokens_per_word']:.3f} tok/word"
              f" | FW2 val {row['ur_fw2_val']['tokens_per_word']:.3f}"
              f" | rarest count {row['rarest_new_token_train_count']}"
              f" | round trip {row['a1_test_raw']['round_trip'] and row['ur_fw2_val']['round_trip']}"
              f" | English same {row['english_identical']}", flush=True)
    json.dump({"merges": args.merges, "results": results}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
