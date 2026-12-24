# Bilingual Urdu–English compact LM: CPT + SFT on Qwen2.5-0.5B

CS 417 semester group project. We adapt `Qwen/Qwen2.5-0.5B` into a bilingual (Urdu–English) instruction-following assistant in two stages:

1. **Continual pre-training (CPT):** full fine-tuning on a mix of Urdu and 20–30% English replay.
2. **Supervised fine-tuning (SFT):** ChatML instruction data in both languages.

We then compare it with the base model and `Qwen2.5-0.5B-Instruct`. The brief is in `docs/reference/semester_project_brief.pdf`.

## Repository layout

```text
configs/            Settings files, so experiments differ only in config, not code
  data/             Source paths (sources.yaml) and CPT mixes (mixes/*.yaml)
  cpt/  sft/  eval/ One file per run (main run, ablations, Mac debug run)
src/urdu_llm/       All reusable code (importable package)
  data/             Normalize, clean, deduplicate, tokenize/pack, mix
  cpt/  sft/        Training code (HF transformers / trl)
  eval/             Perplexity, generation, LLM-as-a-Judge
  utils/            Device/precision detection, I/O, seeding
scripts/            Command-line entry points that call src/ (run on Mac or Kaggle)
notebooks/          Analysis notebooks (figures for the report) and kaggle/ runner notebooks
data/               Not in git; see data/README.md
  raw/              Downloaded or collected sources, never edited
  interim/          Cleaned and deduplicated text per source
  processed/        Token pools (uint32) and mix indices: what goes to Kaggle
outputs/            Not in git: checkpoints, logs, eval generations
reports/            Technical report draft and figures/
demo/               Gradio chat demo
docs/               DATA_SOURCES.md and other project docs; reference/ (briefs, Assignment 1) is not in git
tests/              Unit tests (python -m pytest tests/)
```

**How the pieces fit:**
- The logic lives once in `src/urdu_llm/`.
- `scripts/` are thin command-line wrappers, used for local runs.
- `notebooks/` are thin wrappers too: report analysis, plus Kaggle notebooks that install this repo and call the same scripts.

## Setup

**Mac** (small runs, data processing, evaluation, demo):

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt torch
uv pip install -e .
```

**Kaggle** (main CPT runs): in a notebook from `notebooks/kaggle/`:
1. Get this repo onto Kaggle, either with `git clone` (needs internet enabled and a GitHub token in Kaggle Secrets if the repo is private) or by uploading it as a Kaggle Dataset.
2. `pip install -r requirements.txt && pip install -e .`. Kaggle already provides PyTorch with CUDA.
3. Attach the packed training data from `data/processed/` as a private Kaggle Dataset.

**Precision:**
- T4/P100 GPUs have no bf16: keep fp32 master weights and train with fp16 mixed precision.
- On the Mac (MPS), use bf16.
- `python scripts/cpt/check_precision.py` compares fp32, fp16 and bf16 losses on real data; run it once on a new GPU type.

**Run CPT:**

```bash
python scripts/cpt/train_cpt.py --config configs/cpt/mac_smoke.yaml          # 20-step Mac check
python scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml --resume auto
torchrun --nproc_per_node 2 scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml \
    --set data_dir=/kaggle/input/<dataset> output_dir=/kaggle/working/cpt_main   # Kaggle 2xT4
```

`--resume auto` continues from the newest checkpoint, so a run can span several 12-hour Kaggle sessions. Each run writes `metrics.jsonl`, `run_info.json` and `summary.json`.

## Workflow and status

| Stage | Output | Status |
|---|---|---|
| 1a. Collect data | `data/raw/` (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)) | ✅ done |
| 1b. Clean, deduplicate, decontaminate | `data/interim/` (see [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)) | ✅ done |
| 1c. Tokenize into pools, build mixes | `data/processed/` | ✅ done: 258.6M Urdu + 109M English tokens |
| 2a. CPT training code | `scripts/cpt/`, `src/urdu_llm/cpt/`, `configs/cpt/` | ✅ done: smoke, resume and precision checks pass on the Mac |
| 2b. Urdu vocabulary extension for the Qwen tokenizer | extended tokenizer | ⏳ next |
| 2c. CPT runs on Kaggle | checkpoint in `outputs/` and on the HF Hub | ⏳ |
| 3. SFT (ChatML) | checkpoint | ⏳ |
| 4. Evaluation and ablations (Urdu ratio; CPT→SFT vs SFT-only) | `reports/` | ⏳ |
| 5. Report (4–6 pages) and Gradio demo | `reports/`, `demo/` | ⏳ |

## Conventions

- **Never edit `data/raw/`.** Each later stage writes a new folder plus a `manifest.json` (inputs, counts, checksums, seed).
- **Seed 417 everywhere**, matching Assignment 1.
- **Measure token counts and mix ratios with the Qwen2.5 tokenizer.** Store token IDs as `uint32`, because Qwen's vocabulary (151k) overflows `uint16`.
- **Use the same `normalize()`** (`src/urdu_llm/data/normalize.py`) on training data, eval sets, SFT data and demo input.
