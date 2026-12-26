"""Held-out bits per byte / perplexity for every model in configs/eval/ppl.yaml.

  python scripts/eval/eval_ppl.py --config configs/eval/ppl.yaml
  python scripts/eval/eval_ppl.py --config configs/eval/ppl.yaml --models base cpt --set max_docs=20
  python scripts/eval/ppl_report.py --config configs/eval/ppl.yaml        # table + bootstrap intervals

Writes <output_dir>/<model>/ppl.json (totals per set) and per_doc.npz (per-document NLL and bytes).
A model whose ppl.json already exists is skipped (so an interrupted run can be continued), unless --force.
See urdu_llm.eval.ppl for what is measured and why.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from urdu_llm.cpt.train import git_commit, load_config
from urdu_llm.eval.ppl import chat_items, load_pool_texts, score, summarise, text_items
from urdu_llm.sft.data import read_examples, val_groups
from urdu_llm.utils.device import detect_precision


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_sets(cfg: dict) -> dict:
    """{name: ("text", [str]) | ("chat", [example])}, the same for every model."""
    sets = {}
    for name, spec in (cfg.get("text_sets") or {}).items():
        texts = load_pool_texts(cfg["pools_dir"], spec["pool"], os.path.join(cfg["pools_tokenizer"], "tokenizer.json"),
                                cfg.get("max_docs"))
        sets[name] = ("text", texts)
    if cfg.get("sft_val"):
        for name, rows in val_groups(read_examples(cfg["sft_val"])).items():
            sets[name] = ("chat", rows[:cfg.get("max_docs")])
    return sets


def evaluate_model(name: str, spec: dict, sets: dict, cfg: dict, hw: dict) -> None:
    out_dir = os.path.join(cfg["output_dir"], name)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(spec.get("tokenizer") or spec["path"])
    model = AutoModelForCausalLM.from_pretrained(spec["path"], revision=spec.get("revision"), dtype=torch.float32,
                                                 attn_implementation="sdpa").to(hw["device"])
    rows = model.get_input_embeddings().weight.shape[0]
    if rows < len(tokenizer):
        raise ValueError(f"{name}: {rows} embedding rows < {len(tokenizer)} tokens; give the model its own tokenizer")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    results, per_doc = {}, {}
    for set_name, (kind, data) in sets.items():
        ts = time.time()
        if kind == "text":
            items, counts = text_items(data, tokenizer, cfg["max_len"], cfg["stride"])
        else:
            items, counts = chat_items(data, tokenizer, cfg.get("system_prompt"))
        last = [0.0]

        def progress(done, total):
            if time.time() - last[0] > 60:
                last[0] = time.time()
                log(f"  {name}/{set_name}: {done}/{total} sequences")

        nll = score(model, items, len(data), pad_id, hw["precision"], cfg["batch_size"], progress)
        results[set_name] = {"kind": kind, **summarise(nll, counts), "windows": len(items),
                             "seconds": round(time.time() - ts, 1)}
        per_doc[f"{set_name}__nll"] = nll
        per_doc[f"{set_name}__bytes"] = np.asarray(counts["bytes"], dtype=np.int64)
        log(f"{name}/{set_name}: bpb {results[set_name]['bpb']:.4f} | word ppl {results[set_name]['word_ppl']} "
            f"| token ppl {results[set_name]['token_ppl']} | {results[set_name]['seconds']} s")
    np.savez(os.path.join(out_dir, "per_doc.npz"), **per_doc)
    info = {"model": name, "path": spec["path"], "tokenizer": spec.get("tokenizer") or spec["path"],
            "model_commit": getattr(model.config, "_commit_hash", None), "vocab": len(tokenizer),
            "finished": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
            "hardware": hw, "seconds": round(time.time() - t0, 1),
            "settings": {k: cfg.get(k) for k in ("max_len", "stride", "batch_size", "max_docs", "system_prompt")},
            "sets": results}
    with open(os.path.join(out_dir, "ppl.json"), "w") as f:     # written last: it marks the model as done
        json.dump(info, f, indent=1, ensure_ascii=False)
    del model
    if hw["device"] == "cuda":
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/ppl.yaml")
    ap.add_argument("--models", nargs="*", help="subset of the config's models (default: all)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--model-path", nargs="*", default=[], metavar="NAME=PATH",
                    help="override a model's path (e.g. where Kaggle mounted it)")
    ap.add_argument("--force", action="store_true", help="re-evaluate models that already have results")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    for item in args.model_path:
        k, v = item.split("=", 1)
        cfg["models"][k]["path"] = v
    names = args.models or list(cfg["models"])
    unknown = set(names) - set(cfg["models"])
    if unknown:
        sys.exit(f"unknown models: {sorted(unknown)}")
    hw = detect_precision(cfg.get("precision"))
    log(f"device {hw['device_name']} ({hw['precision']}) | models {names}")
    sets = load_sets(cfg)
    log("sets: " + ", ".join(f"{k} ({kind}, {len(v)})" for k, (kind, v) in sets.items()))
    for name in names:
        if os.path.exists(os.path.join(cfg["output_dir"], name, "ppl.json")) and not args.force:
            log(f"{name}: already evaluated, skipping")
            continue
        log(f"{name}: {cfg['models'][name]['path']}")
        evaluate_model(name, cfg["models"][name], sets, cfg, hw)


if __name__ == "__main__":
    main()
