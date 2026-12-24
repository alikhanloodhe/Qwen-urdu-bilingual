"""Check mixed precision against fp32 on real data, and (on CUDA) measure training-step memory.

Run this first in every new environment (Kaggle T4/P100 train in fp16, where Qwen2 activations
can overflow).
1. Precision: loss per precision (one 1024-token block at a time, gradient checkpointing on, as in
   training), relative gap to fp32, and whether gradients are finite.
2. Memory (CUDA, --memory): peak GPU memory of one full CPT optimizer step (fp32 weights + fused
   AdamW + fp16/bf16 autocast + checkpointing) per micro-batch size, and the largest micro-batch
   that fits with headroom for DDP's gradient buckets. Written to --memory-out as JSON.

  python scripts/cpt/check_precision.py --data_dir data/processed_ur8k --tokenizer tokenizer/qwen2.5-urdu-8k
  python scripts/cpt/check_precision.py --data_dir /kaggle/input/<dataset> --tokenizer tokenizer/qwen2.5-urdu-8k \
      --memory --memory-out /kaggle/working/runs/memory.json
"""
import argparse
import gc
import json
import os

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from urdu_llm.cpt.vocab import extend_embeddings, load_tokenizer_json
from urdu_llm.data.mix import PoolBlockDataset
from urdu_llm.utils.device import detect_precision


def load(args, device):
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    if args.tokenizer:
        print(extend_embeddings(model, load_tokenizer_json(hf_hub_download(args.model, "tokenizer.json")),
                                load_tokenizer_json(args.tokenizer)))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device)


def precision_check(model, args, device):
    dtypes = {"fp32": None, "fp16": torch.float16}
    if device != "cuda" or torch.cuda.is_bf16_supported(including_emulation=False):
        dtypes["bf16"] = torch.bfloat16
    model.train()
    for pool in args.pools:
        ds = PoolBlockDataset(os.path.join(args.data_dir, "pools"), pool, 1024, args.blocks)
        ref = None
        for name, dt in dtypes.items():
            model.zero_grad(set_to_none=True)
            total = 0.0
            for i in range(len(ds)):
                x = torch.from_numpy(ds[i]).long()[None].to(device)
                with torch.autocast(device_type=device, dtype=dt, enabled=dt is not None):
                    loss = model(input_ids=x, labels=x).loss / len(ds)
                loss.backward()
                total += loss.item()
            finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            ref = total if ref is None else ref
            print(f"{pool:<14} {name}: loss {total:.4f}  rel. gap to fp32 {abs(total - ref) / ref:.2%}  "
                  f"grads finite: {finite}", flush=True)
    model.zero_grad(set_to_none=True)


def memory_check(model, args, precision):
    dt = torch.float16 if precision == "fp16" else torch.bfloat16
    total = torch.cuda.get_device_properties(0).total_memory
    # DDP keeps a second copy of the gradients in its buckets (4 bytes per parameter), plus margin.
    reserve = 4 * sum(p.numel() for p in model.parameters()) + 0.6 * 2**30
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    ds = PoolBlockDataset(os.path.join(args.data_dir, "pools"), args.pools[0], 1024, max(args.micro))
    out = {"gpu": torch.cuda.get_device_name(0), "total_gib": total / 2**30,
           "ddp_reserve_gib": reserve / 2**30, "precision": precision, "peak_gib": {}, "fits": {}}
    for micro in sorted(args.micro):
        opt.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.stack([torch.from_numpy(ds[i]).long() for i in range(micro)]).cuda()
            for _ in range(2):                           # 2nd step: optimizer state exists
                with torch.autocast(device_type="cuda", dtype=dt):
                    loss = model(input_ids=x, labels=x).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated()
            out["peak_gib"][micro] = peak / 2**30
            out["fits"][micro] = bool(peak + reserve < 0.97 * total)
        except torch.OutOfMemoryError:
            out["peak_gib"][micro] = None
            out["fits"][micro] = False
        print(f"micro-batch {micro}: peak {out['peak_gib'][micro]} GiB, fits with DDP: {out['fits'][micro]}",
              flush=True)
        if not out["fits"][micro]:
            break
    ok = [m for m, f in out["fits"].items() if f]
    out["best_micro_batch"] = max(ok) if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--pools", nargs="+", default=["ur_a1_val", "en_fwedu_val"])
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tokenizer", default=None, help="extended tokenizer the pools were built with")
    ap.add_argument("--memory", action="store_true", help="CUDA only: measure one CPT step per micro-batch")
    ap.add_argument("--micro", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--memory-out", default=None)
    args = ap.parse_args()
    hw = detect_precision()
    device = hw["device"]
    model = load(args, device)
    precision_check(model, args, device)
    if args.memory and device == "cuda":
        out = memory_check(model, args, hw["precision"])
        print(json.dumps(out, indent=1))
        if args.memory_out:
            os.makedirs(os.path.dirname(args.memory_out) or ".", exist_ok=True)
            json.dump(out, open(args.memory_out, "w"), indent=1)


if __name__ == "__main__":
    main()
