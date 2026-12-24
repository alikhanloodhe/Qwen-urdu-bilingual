"""Push notebooks/kaggle/cpt_train.ipynb to Kaggle as a private GPU (T4 x2) notebook for one TASK, and run it.

Each task becomes its own Kaggle notebook (urdu-cpt-<task>), so later tasks can attach the
stage-1 notebook's output as an input. Needs the Kaggle CLI logged in (`kaggle auth login`).

  python scripts/kaggle/push_kernel.py --task stage1 --dataset <user>/<data-dataset-slug>
  python scripts/kaggle/push_kernel.py --task stage2 --dataset <user>/<slug> --after stage1
  python scripts/kaggle/push_kernel.py --task stage2 --dataset <user>/<slug> --after stage1 --resume
  kaggle kernels status <user>/urdu-cpt-stage1
  kaggle kernels output <user>/urdu-cpt-stage1 -p outputs/kaggle/stage1
"""
import argparse
import json
import os
import subprocess
import tempfile

NOTEBOOK = "notebooks/kaggle/cpt_train.ipynb"
TASKS = ["stage1", "stage2", "ablation_ur50", "ablation_ur75", "ablation_ur90", "ablation_ur100"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--dataset", required=True, help="<user>/<slug> of the private data dataset")
    ap.add_argument("--user", help="Kaggle username (default: the dataset's owner)")
    ap.add_argument("--after", action="append", default=[], choices=TASKS,
                    help="attach the output of this task's notebook (stage1 for stage2/ablations)")
    ap.add_argument("--resume", action="store_true", help="also attach this notebook's own previous output")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    user = args.user or args.dataset.split("/")[0]
    slug = f"urdu-cpt-{args.task.replace('_', '-')}"

    nb = json.load(open(NOTEBOOK))
    params = next(c for c in nb["cells"] if "parameters" in c["metadata"].get("tags", []))
    src = "".join(params["source"]).replace('TASK = "stage1"', f'TASK = "{args.task}"')
    if args.max_hours:
        src = src.replace("MAX_HOURS = 10.5", f"MAX_HOURS = {args.max_hours}")
    params["source"] = src.splitlines(True)

    kernels = [f"{user}/urdu-cpt-{t.replace('_', '-')}" for t in args.after]
    if args.resume:
        kernels.append(f"{user}/{slug}")
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "cpt_train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [args.dataset], "kernel_sources": kernels, "competition_sources": []}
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
