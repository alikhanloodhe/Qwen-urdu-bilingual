"""Generate every model's reply to the judge prompts, with the same chat template and decoding for all.

  python scripts/eval/generate_replies.py                               # all models in configs/eval/judge.yaml
  python scripts/eval/generate_replies.py --models base --limit 4       # quick check
  python scripts/eval/generate_replies.py --model-path sft_cpt=/kaggle/input/.../final

Writes <output_dir>/<model>.jsonl ({"id", "reply", "new_tokens", "finished"}) and <model>.meta.json
(settings, prompt-set hash, model path and commit). A model whose files exist is skipped unless --force.
Every model gets the same system prompt and ChatML conversation (base Qwen included, so it is judged as
a chat model would be used) and the same decoding: Qwen2.5-Instruct's recommended sampling settings with
a fixed seed (see configs/eval/judge.yaml for why not greedy).
"""
import argparse
import json
import os
import sys
import time

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from urdu_llm.cpt.train import git_commit


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.float16          # fp16 matched fp32 on the T4 (CPT precision check)
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


@torch.no_grad()
def generate(model, tokenizer, prompts, gen, device):
    stop = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    texts = [tokenizer.apply_chat_template([{"role": "system", "content": gen["system_prompt"]}, *p["messages"]],
                                           tokenize=False, add_generation_prompt=True) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: -len(tokenizer(texts[i])["input_ids"]))
    out, bs = {}, gen["batch_size"]
    torch.manual_seed(gen.get("seed", 0))      # same seed and batch order for every model: reproducible
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        sampling = ({"temperature": gen["temperature"], "top_p": gen["top_p"], "top_k": gen["top_k"]}
                    if gen["do_sample"] else {"temperature": None, "top_p": None, "top_k": None})
        seqs = model.generate(**enc, max_new_tokens=gen["max_new_tokens"], do_sample=gen["do_sample"],
                              repetition_penalty=gen["repetition_penalty"], eos_token_id=stop,
                              pad_token_id=tokenizer.pad_token_id, **sampling)
        for row, i in enumerate(idx):
            new = seqs[row, enc["input_ids"].shape[1]:].tolist()
            finished = any(t in stop for t in new)
            if finished:
                new = new[:min(new.index(t) for t in stop if t in new)]
            out[prompts[i]["id"]] = {"id": prompts[i]["id"],
                                     "reply": tokenizer.decode(new, skip_special_tokens=True).strip(),
                                     "new_tokens": len(new), "finished": finished}
        log(f"  {min(b + bs, len(order))}/{len(order)} prompts")
    return [out[p["id"]] for p in prompts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/judge.yaml")
    ap.add_argument("--prompts", help="default: the config's prompts.path")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--model-path", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--output-dir")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--limit", type=int, help="only the first N prompts (a quick check)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    gen = cfg["generation"]
    if args.batch_size:
        gen["batch_size"] = args.batch_size
    for item in args.model_path:
        k, v = item.split("=", 1)
        gen["models"][k]["path"] = v
    out_dir = args.output_dir or gen["output_dir"]
    path = args.prompts or cfg["prompts"]["path"]
    prompts = [json.loads(line) for line in open(path, encoding="utf-8")][:args.limit]
    prompt_hash = open(path + ".sha").read().strip() if os.path.exists(path + ".sha") else None
    names = args.models or list(gen["models"])
    if set(names) - set(gen["models"]):
        sys.exit(f"unknown models: {sorted(set(names) - set(gen['models']))}")
    os.makedirs(out_dir, exist_ok=True)
    device, dtype = device_and_dtype()
    log(f"{device} {dtype} | {len(prompts)} prompts (hash {prompt_hash}) | models {names}")

    for name in names:
        dest = os.path.join(out_dir, f"{name}.jsonl")
        if os.path.exists(dest + ".meta.json") and not args.force:
            log(f"{name}: already generated, skipping")
            continue
        spec, t0 = gen["models"][name], time.time()
        log(f"{name}: {spec['path']}")
        tokenizer = AutoTokenizer.from_pretrained(spec.get("tokenizer") or spec["path"], padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = "<|endoftext|>"
        model = AutoModelForCausalLM.from_pretrained(spec["path"], dtype=dtype, attn_implementation="sdpa").to(device)
        model.eval()
        rows = generate(model, tokenizer, prompts, gen, device)
        with open(dest, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = {"model": name, "path": spec["path"], "model_commit": getattr(model.config, "_commit_hash", None),
                "repo_commit": git_commit(), "prompts": path, "prompt_hash": prompt_hash, "n": len(rows),
                "settings": {k: v for k, v in gen.items() if k not in ("models", "output_dir")},
                "device": device, "dtype": str(dtype), "seconds": round(time.time() - t0),
                "unfinished": sum(not r["finished"] for r in rows)}
        json.dump(meta, open(dest + ".meta.json", "w"), indent=1)     # written last: marks the model done
        log(f"{name}: done in {meta['seconds']} s, {meta['unfinished']} replies hit max_new_tokens")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
