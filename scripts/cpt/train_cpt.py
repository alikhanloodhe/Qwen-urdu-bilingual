"""Continual pre-training entry point (Mac or Kaggle).

  python scripts/cpt/train_cpt.py --config configs/cpt/mac_smoke.yaml
  python scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml --resume auto
  torchrun --nproc_per_node 2 scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml \
      --set data_dir=/kaggle/input/urdu-cpt-data output_dir=/kaggle/working/cpt_main

--resume auto   continue from the newest checkpoint in output_dir (e.g. a new Kaggle session)
--resume PATH   continue from a specific checkpoint folder
--set k=v ...   override any config value (YAML syntax)
"""
import argparse
import json

from urdu_llm.cpt.train import last_checkpoint, load_config, train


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
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
