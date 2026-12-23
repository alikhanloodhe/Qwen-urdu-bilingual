# notebooks/

Notebooks are thin: they import `urdu_llm` or call `scripts/`, and contain no logic that isn't also in `src/`. The same code then runs identically from the terminal, on the Mac and on Kaggle.

Planned notebooks (numbered in pipeline order):

| Notebook | Purpose |
|---|---|
| `01_data_overview.ipynb` | Dataset statistics, cleaning losses and mix composition (tables and figures for the report) |
| `02_cpt_analysis.ipynb` | CPT train/val loss curves; Urdu and English perplexity before and after CPT |
| `03_sft_analysis.ipynb` | SFT loss curves; sample generations |
| `04_eval_results.ipynb` | LLM-as-a-Judge scores; Experiment 1 (Urdu ratio) and Experiment 2 (CPT→SFT vs SFT only) |
| `kaggle/cpt_train.ipynb` | Kaggle runner: install the repo, attach the data Dataset, run CPT, save checkpoints to `/kaggle/working` |
| `kaggle/sft_train.ipynb` | Kaggle runner for SFT |
| `kaggle/eval.ipynb` | Kaggle runner for GPU-heavy evaluation |

Clear large outputs before committing.
