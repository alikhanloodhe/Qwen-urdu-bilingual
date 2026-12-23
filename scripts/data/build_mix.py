"""Stage 3: build a training mix (block index) from a mix config -> data/processed/mixes/<name>/.

Usage:
  python scripts/data/build_mix.py configs/data/mixes/main_ur75.yaml
  python scripts/data/build_mix.py configs/data/mixes/*.yaml
"""
import argparse
import json
import os

import yaml

from urdu_llm.data.mix import build_mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--pools", default="data/processed/pools")
    ap.add_argument("--out", default="data/processed/mixes")
    args = ap.parse_args()
    for path in args.configs:
        cfg = yaml.safe_load(open(path))
        m = build_mix(cfg, args.pools, os.path.join(args.out, cfg["name"]))
        print(f"{cfg['name']}: {m['blocks']:,} blocks, {m['tokens']:,} tokens, "
              f"languages {json.dumps(m['language_share'])}, pool use {json.dumps(m['fraction_of_pool_used'])}")


if __name__ == "__main__":
    main()
