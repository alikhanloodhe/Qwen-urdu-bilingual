"""Download a token-budgeted, reproducible random subset of a Hugging Face parquet dataset.

Instead of downloading whole shards, this reads randomly chosen parquet row groups
(1,000 docs each for FineWeb) over HTTP until a Qwen2.5 token target is reached.
Row groups are drawn from every shard with a fixed seed, so the sample spans the
whole dataset (all crawl dumps) and can be rebuilt exactly.

Examples:
  python scripts/data/download_hf_subset.py --repo HuggingFaceFW/fineweb-edu \
      --prefix sample/10BT --target-tokens 110_000_000 --out data/raw/fineweb_edu
  python scripts/data/download_hf_subset.py --repo HuggingFaceFW/fineweb-2 \
      --prefix data/urd_Arab/train --target-tokens 60_000_000 --out data/raw/fineweb2_urd
"""
import argparse
import datetime as dt
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from transformers import AutoTokenizer

DROP_COLUMNS = {"file_path", "top_langs"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True, help="folder of parquet shards inside the repo")
    ap.add_argument("--target-tokens", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=417)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--workers", type=int, default=8, help="row groups fetched in parallel")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    name = os.path.basename(os.path.normpath(args.out))
    out_path = os.path.join(args.out, f"{name}.jsonl")
    tmp_path = out_path + ".partial"

    api, fs = HfApi(), HfFileSystem()
    revision = api.dataset_info(args.repo).sha  # pin the exact dataset version
    files = sorted(
        f.path for f in api.list_repo_tree(args.repo, path_in_repo=args.prefix, repo_type="dataset",
                                           recursive=True, revision=revision)
        if f.path.endswith(".parquet")
    )
    local = threading.local()  # one open file handle per thread and shard (handles are not thread-safe)

    def parquet(path):
        cache = local.__dict__.setdefault("handles", {})
        if path not in cache:
            cache[path] = pq.ParquetFile(fs.open(f"datasets/{args.repo}@{revision}/{path}"))
        return cache[path]

    with ThreadPoolExecutor(args.workers) as pool:
        counts = list(pool.map(lambda p: parquet(p).metadata.num_row_groups, files))
        groups = [(p, i) for p, n in zip(files, counts) for i in range(n)]
        random.Random(args.seed).shuffle(groups)
        columns = [c for c in parquet(files[0]).schema_arrow.names if c not in DROP_COLUMNS]
        print(f"{args.repo}@{revision[:8]}: {len(files)} shards, {len(groups):,} row groups", flush=True)

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        docs = tokens = 0
        used = []
        t0 = time.time()
        fetch = lambda g: parquet(g[0]).read_row_group(g[1], columns=columns).to_pylist()
        with open(tmp_path, "w", encoding="utf-8") as out:
            # Fetch a batch of row groups in parallel, then consume them in shuffled order,
            # so the output is identical to a sequential run with the same seed.
            for start in range(0, len(groups), args.workers):
                if tokens >= args.target_tokens:
                    break
                batch = groups[start:start + args.workers]
                for (path, rg), rows in zip(batch, pool.map(fetch, batch)):
                    if tokens >= args.target_tokens:
                        break
                    lengths = [len(ids) for ids in
                               tok([r["text"] for r in rows], add_special_tokens=False)["input_ids"]]
                    for r, n in zip(rows, lengths):
                        r["n_qwen_tokens"] = n
                        out.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                    docs += len(rows)
                    tokens += sum(lengths)
                    used.append([path, rg])
                print(f"  {len(used):4d} row groups | {docs:,} docs | {tokens / 1e6:.1f}M tokens | "
                      f"{time.time() - t0:.0f}s", flush=True)
    os.replace(tmp_path, out_path)

    manifest = {
        "repo": args.repo, "revision": revision, "prefix": args.prefix, "seed": args.seed,
        "tokenizer": args.tokenizer, "target_tokens": args.target_tokens,
        "documents": docs, "qwen_tokens": tokens, "bytes": os.path.getsize(out_path),
        "row_groups_used": used, "downloaded_at": dt.datetime.now().isoformat(timespec="seconds"),
        "note": "Raw subset: not yet cleaned, deduplicated or decontaminated against eval sets.",
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"done: {docs:,} docs, {tokens / 1e6:.1f}M Qwen tokens -> {out_path}")


if __name__ == "__main__":
    main()
