"""Stage 1b: clean, deduplicate and decontaminate the raw CPT sources -> data/interim/.

Urdu  (A1 corpus train/val/test + FineWeb-2 Urdu):
  1. fix encoding damage, normalize (A1 rules), drop lines with U+FFFD
  2. exact dedup (priority test > val > train)
  3. near dedup with MinHash-LSH; any train doc near-identical to a val/test doc is dropped
     (decontamination of the perplexity sets)
  4. corpus-aware boilerplate removal (repeated lines, site-name title suffixes)
  5. quality filters (length, script, Urdu function words, repetition, teaser pages)
  6. exact dedup again; hold out 1% of FineWeb-2 as extra validation
English (FineWeb-Edu): light cleaning, filters, exact + near dedup, 1% held out.

Every stage is accounted for in data/interim/manifest.json; examples of removed text go to
data/interim/audit/. Usage:  python scripts/data/clean_corpus.py [--limit N]
"""
import argparse
import datetime as dt
import json
import os
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import yaml

from urdu_llm.data import clean, dedup
from urdu_llm.data.io import read_eot_txt, read_jsonl, sha256_file, text_hash, write_jsonl

SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
HOLDOUT_FRACTION = 0.01


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Ledger:
    """Tracks which documents are alive, why others were removed, and per-stage totals."""

    def __init__(self, docs):
        self.docs = docs
        self.stages = []
        self.removed = defaultdict(list)  # reason -> list of doc indices

    def alive(self):
        return [d for d in self.docs if d["status"] is None]

    def drop(self, d, reason):
        d["status"] = reason
        self.removed[reason].append(d)

    def tally(self, stage):
        t = defaultdict(lambda: {"docs": 0, "bytes": 0})
        for d in self.alive():
            k = f'{d["source"]}/{d["split"]}'
            t[k]["docs"] += 1
            t[k]["bytes"] += len(d["text"].encode("utf-8"))
        self.stages.append({"stage": stage, "totals": dict(sorted(t.items()))})
        total = sum(v["docs"] for v in t.values())
        log(f"  {stage}: {total:,} docs alive")


def exact_dedup(ledger, reason):
    best = {}
    for d in sorted(ledger.alive(), key=lambda d: SPLIT_PRIORITY[d["split"]]):
        h = text_hash(d["text"])
        if h in best:
            ledger.drop(d, reason)
        else:
            best[h] = d


def near_dedup(ledger, pool, examples):
    docs = ledger.alive()
    sigs = np.stack(list(pool.imap(dedup.signature, (d["text"] for d in docs), chunksize=64)))
    ids = dedup.cluster(sigs)
    groups = defaultdict(list)
    for d, c in zip(docs, ids):
        groups[c].append(d)
    for members in groups.values():
        if len(members) == 1:
            continue
        evals = [d for d in members if d["split"] != "train"]
        if evals:  # decontaminate: keep every eval doc, drop all train docs in the cluster
            for d in members:
                if d["split"] == "train":
                    ledger.drop(d, "near_duplicate_of_eval_doc")
        else:      # keep the longest copy
            keep = max(members, key=lambda d: len(d["text"]))
            for d in members:
                if d is not keep:
                    ledger.drop(d, "near_duplicate")
        if len(examples) < 30:
            examples.append([m["text"][:200] for m in members[:3]])


def holdout(ledger, source, seed):
    cands = [d for d in ledger.alive() if d["source"] == source and d["split"] == "train"]
    rng = random.Random(seed)
    for d in rng.sample(cands, max(1, round(HOLDOUT_FRACTION * len(cands)))):
        d["split"] = "val"


def write_outputs(ledger, lang, out_root):
    by_split = defaultdict(list)
    for d in ledger.alive():
        by_split[d["split"]].append({"id": d["id"], "source": d["source"], "text": d["text"]})
    files = {}
    for split, recs in sorted(by_split.items()):
        path = os.path.join(out_root, lang, f"{split}.jsonl")
        write_jsonl(path, recs)
        files[f"{lang}/{split}.jsonl"] = {"documents": len(recs), "sha256": sha256_file(path)}
    return files


def removal_samples(ledger, k=15):
    return {reason: [d["text"][:300] for d in ds[:k]] for reason, ds in ledger.removed.items()}


def run_urdu(cfg, pool, limit, seed, audit):
    docs = []
    a1 = cfg["urdu"]["a1_corpus"]["path"]
    for split in ("train", "val", "test"):
        for i, text in enumerate(read_eot_txt(os.path.join(a1, f"{split}.txt"))):
            if limit and i >= limit:
                break
            docs.append({"id": f"a1-{split}-{i}", "source": "a1_corpus", "split": split, "text": text})
    for i, r in enumerate(read_jsonl(cfg["urdu"]["fineweb2_urd"]["path"])):
        if limit and i >= limit:
            break
        docs.append({"id": r["id"], "source": "fineweb2_urd", "split": "train", "text": r["text"]})
    for d in docs:
        d["status"] = None
    ledger = Ledger(docs)
    ledger.tally("raw")

    counts = Counter()
    for d, (text, c) in zip(docs, pool.imap(clean.fix_urdu_job, (d["text"] for d in docs), chunksize=64)):
        d["text"] = text
        counts.update(c)
    for d in docs:
        if not d["text"]:
            ledger.drop(d, "empty_after_fix")
    ledger.tally("1_fix_encoding_normalize")

    exact_dedup(ledger, "exact_duplicate")
    ledger.tally("2_exact_dedup")

    near_examples = []
    near_dedup(ledger, pool, near_examples)
    ledger.tally("3_near_dedup_and_decontamination")

    alive = ledger.alive()
    line_df, suffix_df = clean.count_corpus_stats(d["text"] for d in alive)
    for d in alive:
        d["text"] = clean.strip_boilerplate(d["text"], line_df, suffix_df, counts)
    ledger.tally("4_boilerplate_removal")

    for d in ledger.alive():
        if reason := clean.urdu_reject_reason(d["text"]):
            ledger.drop(d, reason)
    ledger.tally("5_quality_filters")

    exact_dedup(ledger, "exact_duplicate_after_cleaning")
    holdout(ledger, "fineweb2_urd", seed)
    ledger.tally("6_final")

    top_boiler = [(l, c) for l, c in line_df.most_common(400)
                  if clean.is_boilerplate(l, line_df)][:60]
    audit["urdu_boilerplate_lines_top"] = [{"line": l, "documents": c} for l, c in top_boiler]
    audit["urdu_title_suffixes_top"] = suffix_df.most_common(40)
    audit["urdu_near_duplicate_examples"] = near_examples
    audit["urdu_removed_samples"] = removal_samples(ledger)
    return ledger, dict(counts)


def run_english(cfg, pool, limit, seed, audit):
    docs = []
    for i, r in enumerate(read_jsonl(cfg["english"]["fineweb_edu"]["path"])):
        if limit and i >= limit:
            break
        docs.append({"id": r["id"], "source": "fineweb_edu", "split": "train",
                     "text": clean.clean_english(r["text"]), "status": None})
    ledger = Ledger(docs)
    ledger.tally("raw_and_whitespace_cleanup")
    for d in docs:
        if reason := clean.english_reject_reason(d["text"]):
            ledger.drop(d, reason)
    ledger.tally("1_quality_filters")
    exact_dedup(ledger, "exact_duplicate")
    ledger.tally("2_exact_dedup")
    near_examples = []
    near_dedup(ledger, pool, near_examples)
    ledger.tally("3_near_dedup")
    holdout(ledger, "fineweb_edu", seed)
    ledger.tally("4_final")
    audit["english_near_duplicate_examples"] = near_examples
    audit["english_removed_samples"] = removal_samples(ledger)
    return ledger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="configs/data/sources.yaml")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--limit", type=int, default=0, help="debug: max docs per input file")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.sources))
    seed = cfg["seed"]
    t0 = time.time()
    audit = {}
    with Pool(args.workers) as pool:
        log("Urdu")
        ur, fix_counts = run_urdu(cfg, pool, args.limit, seed, audit)
        log("English")
        en = run_english(cfg, pool, args.limit, seed, audit)

    files = {**write_outputs(ur, "urdu", args.out), **write_outputs(en, "english", args.out)}
    os.makedirs(os.path.join(args.out, "audit"), exist_ok=True)
    with open(os.path.join(args.out, "audit", "cleaning_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)
    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/data/clean_corpus.py", "seed": seed, "limit": args.limit,
        "settings": {
            "boilerplate_min_docs": clean.BOILERPLATE_MIN_DOCS,
            "boilerplate_min_docs_short_lines": clean.BOILERPLATE_MIN_DOCS_SHORT,
            "title_suffix_min_docs": clean.TITLE_SUFFIX_MIN_DOCS,
            "min_words": clean.MIN_WORDS, "min_arabic_letter_ratio": clean.MIN_ARABIC_LETTER_RATIO,
            "min_urdu_function_word_ratio": clean.MIN_URDU_FUNCTION_WORD_RATIO,
            "max_duplicate_line_fraction": clean.MAX_DUPLICATE_LINE_FRACTION,
            "minhash": {"ngram": dedup.NGRAM, "bands": dedup.BANDS, "rows": dedup.ROWS,
                        "verify_threshold": dedup.VERIFY_THRESHOLD},
            "holdout_fraction": HOLDOUT_FRACTION,
        },
        "urdu": {"stages": ur.stages, "removed_docs": {k: len(v) for k, v in ur.removed.items()},
                 "text_edits": fix_counts},
        "english": {"stages": en.stages, "removed_docs": {k: len(v) for k, v in en.removed.items()}},
        "files": files,
        "runtime_seconds": round(time.time() - t0),
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    log(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
