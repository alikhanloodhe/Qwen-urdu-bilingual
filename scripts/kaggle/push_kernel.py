"""Push a Kaggle notebook as a private GPU (T4 x2) notebook for one TASK, and run it.

CPT tasks use notebooks/kaggle/cpt_train.ipynb (notebook urdu-cpt-<task>); SFT tasks use
notebooks/kaggle/sft_train.ipynb (notebook urdu-<task>, e.g. urdu-sft-both); evaluation tasks use
notebooks/kaggle/<task>.ipynb (notebook urdu-<task>, e.g. urdu-eval-ppl). Each task is its own Kaggle
notebook, so later tasks can attach an earlier one's output as an input.
Needs the Kaggle CLI logged in (`kaggle auth login`).

  python scripts/kaggle/push_kernel.py --task stage1 --dataset <user>/<data-dataset-slug>
  python scripts/kaggle/push_kernel.py --task stage2 --dataset <user>/<slug> --after stage1
  python scripts/kaggle/push_kernel.py --task stage2 --dataset <user>/<slug> --after stage1 --resume
  python scripts/kaggle/push_kernel.py --task sft_both --user <user> --after stage2
  python scripts/kaggle/push_kernel.py --task eval_ppl --dataset <user>/<slug> --after stage2 --after sft_both
  python scripts/kaggle/push_kernel.py --task eval_generate --user <user> --after sft_both
  kaggle kernels status <user>/urdu-cpt-stage1
  kaggle kernels output <user>/urdu-cpt-stage1 -p outputs/kaggle/stage1
"""
import argparse
import json
import os
import subprocess
import tempfile

CPT_TASKS = ["stage1", "stage2", "ablation_ur50", "ablation_ur75", "ablation_ur90", "ablation_ur100"]
SFT_TASKS = ["sft_both", "sft_cpt", "sft_only"]
EVAL_TASKS = ["eval_ppl", "eval_generate"]
TASKS = CPT_TASKS + SFT_TASKS + EVAL_TASKS


def slug_of(task: str) -> str:
    return f"urdu-cpt-{task.replace('_', '-')}" if task in CPT_TASKS else f"urdu-{task.replace('_', '-')}"


def notebook_of(task: str) -> str:
    if task in CPT_TASKS:
        return "notebooks/kaggle/cpt_train.ipynb"
    return "notebooks/kaggle/sft_train.ipynb" if task in SFT_TASKS else f"notebooks/kaggle/{task}.ipynb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--dataset", help="<user>/<slug> of the private CPT data dataset (CPT and eval tasks)")
    ap.add_argument("--user", help="Kaggle username (default: the dataset's owner)")
    ap.add_argument("--after", action="append", default=[], choices=TASKS,
                    help="attach the output of this task's notebook (stage1 for stage2/ablations)")
    ap.add_argument("--resume", action="store_true", help="also attach this notebook's own previous output")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    sft = args.task in SFT_TASKS
    if args.task in CPT_TASKS + ["eval_ppl"] and not args.dataset:
        ap.error("CPT tasks and eval_ppl need --dataset")
    if not args.user and not args.dataset:
        ap.error("give --user (or --dataset, whose owner is used)")
    user = args.user or args.dataset.split("/")[0]
    slug = slug_of(args.task)
    notebook = notebook_of(args.task)

    nb = json.load(open(notebook))
    params = next(c for c in nb["cells"] if "parameters" in c["metadata"].get("tags", []))
    default = 'TASK = "sft_both"' if sft else 'TASK = "stage1"' if args.task in CPT_TASKS else f'TASK = "{args.task}"'
    src = "".join(params["source"]).replace(default, f'TASK = "{args.task}"')
    if args.max_hours:
        src = src.replace("MAX_HOURS = 10.5", f"MAX_HOURS = {args.max_hours}")
    params["source"] = src.splitlines(True)

    kernels = [f"{user}/{slug_of(t)}" for t in args.after]
    if args.resume:
        kernels.append(f"{user}/{slug}")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "cpt_train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [args.dataset] if args.dataset else [], "kernel_sources": kernels, "competition_sources": []}
    with tempfile.TemporaryDirectory() as d:
        json.dump(nb, open(os.path.join(d, "cpt_train.ipynb"), "w"), indent=1)
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(json.dumps(meta, indent=1))
        cmd = ["kaggle", "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"]
        if args.no_run:
            cmd.append("--no-run")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
