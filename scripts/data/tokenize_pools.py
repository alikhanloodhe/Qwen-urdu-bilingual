"""Stage 2: tokenize the cleaned corpus into per-source token pools -> data/processed/pools/.

Each pool is one flat uint32 array of Qwen2.5 token ids with <|endoftext|> after every document:
  <pool>.bin       tokens (np.uint32, memory-mappable)
  <pool>.idx.npy   start offset of every document (np.uint64)
Train pools are written in a seeded random document order, so any prefix is a random sample.
Mixes (Stage 3) pick fixed-length blocks from these pools without copying them.

Usage:  python scripts/data/tokenize_pools.py
        python scripts/data/tokenize_pools.py --tokenizer tokenizer/qwen2.5-urdu-8k --out data/processed_ur8k/pools
"""
import argparse
import datetime as dt
import json
import os
import random
import time

import numpy as np
import yaml
from huggingface_hub import HfApi
from tokenizers import Tokenizer

from urdu_llm.data.io import read_jsonl, sha256_file
from urdu_llm.data.mix import POOL_NAMES, pool_name

BATCH = 2000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_pool(tok, eos, texts, path):
    starts, n = [], 0
    tmp = path + ".partial"
    with open(tmp, "wb") as f:
        for i in range(0, len(texts), BATCH):
            for enc in tok.encode_batch(texts[i:i + BATCH], add_special_tokens=False):
                ids = np.asarray(enc.ids + [eos], dtype=np.uint32)
                starts.append(n)
                n += len(ids)
                f.write(ids.tobytes())
    os.replace(tmp, path)
    np.save(path[:-4] + ".idx.npy", np.asarray(starts, dtype=np.uint64))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="configs/data/sources.yaml")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--out", default="data/processed/pools")
    ap.add_argument("--tokenizer", default=None,
                    help="local tokenizer folder (e.g. the extended one); default: sources.yaml's Hub tokenizer")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.sources))
    seed = cfg["seed"]
    if args.tokenizer:
        tok_name = args.tokenizer
        tok_path = os.path.join(args.tokenizer, "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        tok_revision = "sha256:" + sha256_file(tok_path)
    else:
        tok_name = cfg["tokenizer"]
        tok = Tokenizer.from_pretrained(tok_name)
        tok_revision = HfApi().model_info(tok_name).sha
    eos = tok.token_to_id("<|endoftext|>")
    os.makedirs(args.out, exist_ok=True)

    groups = {}
    for lang in ("urdu", "english"):
        for fname in sorted(os.listdir(os.path.join(args.interim, lang))):
            split = fname.removesuffix(".jsonl")
            for r in read_jsonl(os.path.join(args.interim, lang, fname)):
                groups.setdefault(pool_name(r["source"], split), []).append(r["text"])

    pools = {}
    for name in sorted(groups):
        assert name in POOL_NAMES, name
        texts = groups[name]
        if name.endswith("_train"):
            random.Random(f"{seed}-{name}").shuffle(texts)
        t0 = time.time()
        path = os.path.join(args.out, f"{name}.bin")
        n = write_pool(tok, eos, texts, path)
        pools[name] = {"documents": len(texts), "tokens": n, "bytes_utf8": sum(len(t.encode()) for t in texts),
                       "sha256": sha256_file(path)}
        log(f"{name}: {len(texts):,} docs, {n:,} tokens ({time.time() - t0:.0f}s)")

    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/data/tokenize_pools.py",
        "input": os.path.join(args.interim, "manifest.json"),
        "tokenizer": tok_name, "tokenizer_revision": tok_revision,
        "eos_id": eos, "dtype": "uint32", "seed": seed,
        "train_doc_order": "shuffled with random.Random(f'{seed}-{pool}')",
        "pools": pools,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
