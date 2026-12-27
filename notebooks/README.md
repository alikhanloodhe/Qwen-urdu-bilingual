# notebooks/

Notebooks are thin: they install this repo and call `scripts/`, and contain no logic that isn't also in `src/`. The same code then runs identically from the terminal, on the Mac and on Kaggle.

All notebooks here are Kaggle runners (2 × T4). `scripts/kaggle/push_kernel.py --task <task>` pushes one and starts it; see the main README for the commands.

| Notebook | Tasks | Purpose |
|---|---|---|
| `kaggle/cpt_train.ipynb` | `stage1`, `stage2`, `ablation_ur50/75/90/100` | fp16 check, learning-rate probes, two-stage CPT and the Urdu-ratio ablations |
| `kaggle/sft_train.ipynb` | `sft_both`, `sft_cpt`, `sft_only` | Builds the SFT mix and trains both arms of Experiment 2 |
| `kaggle/eval_ppl.ipynb` | `eval_ppl` | Held-out bits per byte and perplexity for all 5 models |
| `kaggle/eval_generate.ipynb` | `eval_generate` | Replies of all 4 chat models to the 70 judge prompts |

The tables and figures in the report come from the run outputs (`metrics.jsonl`, `summary.json`, `report.md`) written by these runs and by `scripts/eval/`, not from separate analysis notebooks.

Clear large outputs before committing.
