"""Supervised fine-tuning entry point (Mac or Kaggle).

  python scripts/data/build_sft_mix.py                      # once: builds data/sft/sft_mix_v1
  python scripts/sft/train_sft.py --config configs/sft/mac_smoke.yaml
  torchrun --nproc_per_node 2 scripts/sft/train_sft.py --config configs/sft/cpt_sft.yaml \
      --set model=/kaggle/input/.../final output_dir=/kaggle/working/runs/sft_cpt

--resume auto   continue from the newest checkpoint in output_dir (e.g. a new Kaggle session)
--set k=v ...   override any config value (YAML syntax)
"""
import argparse
import json

from urdu_llm.cpt.train import last_checkpoint, load_config
from urdu_llm.sft.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    resume = last_checkpoint(cfg["output_dir"]) if args.resume == "auto" else args.resume
    summary = train(cfg, resume)
    if summary:
        print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
