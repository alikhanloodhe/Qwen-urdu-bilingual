"""Short learning-rate probe: run a config for a few steps at several peak LRs, pick the best.

Each probe uses the config's own settings except: `--steps` optimizer steps, a smaller global batch,
10% warmup, one evaluation at the end, and no checkpoints or saved model (disk stays small).
Score = mean held-out bits per byte over the config's eval pools (two Urdu, one English), so a
fast-adapting LR that hurts English is penalised. Short probes favour higher LRs a little; treat the
result as "which order of magnitude", not an exact optimum.

  python scripts/cpt/lr_probe.py --config configs/cpt/ur8k_stage1_embed.yaml --lrs 3e-4 1e-3 3e-3 \
      --out outputs/lrprobe/stage1.json
  # Kaggle 2xT4: add --nproc 2 --set data_dir=/kaggle/input/<dataset>
"""
import argparse
import json
import os
import statistics
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--lrs", type=float, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--eval-blocks", type=int, default=32)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", required=True, help="results JSON; runs go next to it")
    args = ap.parse_args()
    root = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    launcher = ["torchrun", f"--nproc_per_node={args.nproc}"] if args.nproc > 1 else [sys.executable]
    results = []
    for lr in args.lrs:
        out_dir = f"{root}_lr{lr:g}"
        cmd = [*launcher, "scripts/cpt/train_cpt.py", "--config", args.config, "--set", *args.set,
               f"learning_rate={lr}", f"max_steps={args.steps}", f"global_batch_size={args.global_batch}",
               "warmup_ratio=0.1", "eval_on_start=false", "eval_steps=1000000", "save_steps=1000000",
               "logging_steps=5", f"eval_blocks={args.eval_blocks}", "save_final=false", "save_checkpoints=false", "max_hours=null",
               f"output_dir={out_dir}"]
        print(" ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            results.append({"lr": lr, "failed": True})
            continue
        s = json.load(open(os.path.join(out_dir, "summary.json")))
        bpb = s["final_eval_bpb"]
        losses = [json.loads(l)["loss"] for l in open(os.path.join(out_dir, "metrics.jsonl")) if '"loss"' in l]
        results.append({"lr": lr, "score_mean_bpb": statistics.mean(bpb.values()), "bpb": bpb,
                        "train_loss_logged": losses, "train_loss_mean": s["train_loss"],
                        "tokens_per_second": s["tokens_per_second"]})
        print(json.dumps(results[-1]), flush=True)
    ok = [r for r in results if not r.get("failed")]
    best = min(ok, key=lambda r: r["score_mean_bpb"]) if ok else None
    report = {"config": args.config, "steps": args.steps, "global_batch": args.global_batch,
              "best_lr": best["lr"] if best else None, "results": results}
    json.dump(report, open(args.out, "w"), indent=1)
    print("\nlr        mean bpb   " + "   ".join(ok[0]["bpb"]) if ok else "all probes failed")
    for r in ok:
        print(f"{r['lr']:<9g} {r['score_mean_bpb']:.4f}    " + "   ".join(f"{v:.4f}" for v in r["bpb"].values()))
    print(f"best_lr = {report['best_lr']}")


if __name__ == "__main__":
    main()
