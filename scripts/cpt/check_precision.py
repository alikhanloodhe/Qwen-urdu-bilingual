"""Check that mixed-precision forward/backward matches fp32 on real data blocks.

Run this first in every new environment (Kaggle T4/P100 train in fp16, where Qwen2 activations
can overflow). Prints the loss per precision, the relative gap to fp32, and whether gradients
are finite.

  python scripts/cpt/check_precision.py                       # auto device, fp32 vs fp16 vs bf16
  python scripts/cpt/check_precision.py --data_dir /kaggle/input/<dataset>
  python scripts/cpt/check_precision.py --data_dir data/processed_ur8k --tokenizer tokenizer/qwen2.5-urdu-8k
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM

from huggingface_hub import hf_hub_download

from urdu_llm.cpt.vocab import extend_embeddings, load_tokenizer_json
from urdu_llm.data.mix import PoolBlockDataset
from urdu_llm.utils.device import detect_precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--pools", nargs="+", default=["ur_a1_val", "en_fwedu_val"])
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tokenizer", default=None, help="extended tokenizer the pools were built with")
    args = ap.parse_args()
    device = detect_precision()["device"]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    if args.tokenizer:
        print(extend_embeddings(model, load_tokenizer_json(hf_hub_download(args.model, "tokenizer.json")),
                                load_tokenizer_json(args.tokenizer)))
    model.to(device)
    model.config.use_cache = False
    dtypes = {"fp32": None, "fp16": torch.float16}
    if device != "cuda" or torch.cuda.is_bf16_supported(including_emulation=False):
        dtypes["bf16"] = torch.bfloat16
    for pool in args.pools:
        ds = PoolBlockDataset(os.path.join(args.data_dir, "pools"), pool, 1024, args.blocks)
        x = torch.stack([torch.from_numpy(ds[i]) for i in range(len(ds))]).to(device)
        ref = None
        for name, dt in dtypes.items():
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=dt, enabled=dt is not None):
                loss = model(input_ids=x, labels=x).loss
            loss.backward()
            finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            v = loss.item()
            ref = v if ref is None else ref
            print(f"{pool:<14} {name}: loss {v:.4f}  rel. gap to fp32 {abs(v - ref) / ref:.2%}  "
                  f"grads finite: {finite}")


if __name__ == "__main__":
    main()
