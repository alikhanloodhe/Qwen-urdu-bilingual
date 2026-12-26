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

**Kaggle** (main CPT and SFT runs): in a notebook from `notebooks/kaggle/`:
1. Get this repo onto Kaggle, either with `git clone` (needs internet enabled and a GitHub token in Kaggle Secrets if the repo is private) or by uploading it as a Kaggle Dataset.
2. `pip install -r requirements.txt && pip install -e .`. Kaggle already provides PyTorch with CUDA.
3. Attach the packed training data from `data/processed/` as a private Kaggle Dataset.

The runner is [notebooks/kaggle/cpt_train.ipynb](notebooks/kaggle/cpt_train.ipynb). Set `TASK` and use *Save & Run All (Commit)*:
- `stage1`: fp16 check, learning-rate probes, and stage 1.
- `stage2`: the main run.
- `ablation_urXX`: one ratio ablation.

Runs stop cleanly after `MAX_HOURS` and resume in the next version. With the Kaggle CLI logged in (`kaggle auth login`), `python scripts/kaggle/push_kernel.py --task stage1 --dataset <user>/<slug>` pushes and starts the notebook.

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

**With the Urdu-extended tokenizer** (the planned runs; see [docs/TOKENIZER.md](docs/TOKENIZER.md)), every machine uses the same configs and data in `data/processed_ur8k/`:

```bash
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_stage1_embed.yaml          # stage 1: new embeddings only
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_stage2_main.yaml --resume auto   # stage 2: full CPT
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_ablation_ur90.yaml \
    --set model=<path to stage-1 final>                                                 # one ratio ablation
```

For a fair comparison across machines, keep the same commit, configs, data and seed. T4/P100 run fp16, while Ampere GPUs (e.g. RTX 4060) and Macs run bf16; record the precision of each run (it is in `run_info.json`).

**Run SFT** (data, filters and reasons: [docs/SFT_DATA.md](docs/SFT_DATA.md)):

```bash
python scripts/data/build_sft_mix.py                                   # downloads the 7 datasets, builds data/sft/sft_mix_v2
python scripts/sft/train_sft.py --config configs/sft/mac_smoke.yaml    # 4-step Mac check
python scripts/sft/train_sft.py --config configs/sft/cpt_sft.yaml      # Experiment 2, arm A: CPT -> SFT
python scripts/sft/train_sft.py --config configs/sft/sft_only.yaml     # Experiment 2, arm B: SFT on the base model
```

On Kaggle, [notebooks/kaggle/sft_train.ipynb](notebooks/kaggle/sft_train.ipynb) builds the mix and trains both arms in one session: `python scripts/kaggle/push_kernel.py --task sft_both --user <user> --after stage2`. Each run writes `metrics.jsonl` (Urdu, English and multi-turn validation loss and bits per byte), `summary.json`, `samples.json` (replies to 10 fixed prompts, 2 of them follow-ups) and `final/`.

**Run evaluation: held-out bits per byte / perplexity** (method: `src/urdu_llm/eval/ppl.py`):

```bash
python scripts/eval/eval_ppl.py --config configs/eval/ppl.yaml --models base --set max_docs=16   # quick Mac check
python scripts/eval/eval_ppl.py --config configs/eval/ppl.yaml                                  # all 5 models
python scripts/eval/ppl_report.py --config configs/eval/ppl.yaml      # tables + paired bootstrap intervals
```

Every model (base, Instruct, CPT, CPT→SFT, SFT-only) reads the same held-out text with its own tokenizer: Urdu A1 test, Urdu FineWeb-2 val, English FineWeb-Edu val, and the SFT validation replies (Urdu, English, multi-turn). Bits per byte and word perplexity compare across tokenizers; token perplexity does not. On Kaggle: `python scripts/kaggle/push_kernel.py --task eval_ppl --dataset <user>/processed-ur8k --after stage2 --after sft_both` ([notebooks/kaggle/eval_ppl.ipynb](notebooks/kaggle/eval_ppl.ipynb), both GPUs, ~30–45 min).

## Workflow and status

| Stage | Output | Status |
|---|---|---|
| 1a. Collect data | `data/raw/` (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)) | ✅ done |
| 1b. Clean, deduplicate, decontaminate | `data/interim/` (see [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)) | ✅ done |
| 1c. Tokenize into pools, build mixes | `data/processed/` | ✅ done: 258.6M Urdu + 109M English tokens |
| 2a. CPT training code | `scripts/cpt/`, `src/urdu_llm/cpt/`, `configs/cpt/` | ✅ done: smoke, resume and precision checks pass on the Mac |
| 2b. Urdu vocabulary extension (+8,000 tokens: 3.12 → 1.34 tokens per Urdu word) | `tokenizer/qwen2.5-urdu-8k`, `data/processed_ur8k/` (see [docs/TOKENIZER.md](docs/TOKENIZER.md)) | ✅ done |
| 2c. CPT runs: stage 1 (new embeddings only), stage 2 (full), ratio ablations | `notebooks/kaggle/cpt_train.ipynb` (Kaggle notebooks `urdu-cpt-stage1`, `urdu-cpt-stage2`) | ✅ stage 1 and stage 2 done (Urdu A1 val 1.44 → 0.743 bits per byte; English loss +0.2%); ⏳ ratio ablations |
| 3. SFT (ChatML): data mix, training code, Kaggle runner | `data/sft/`, `scripts/sft/`, `src/urdu_llm/sft/`, `configs/sft/` (see [docs/SFT_DATA.md](docs/SFT_DATA.md)) | ✅ done: both arms trained on Kaggle (`urdu-sft-both`); SFT val Urdu bits per byte 0.471 (CPT→SFT) vs 0.603 (SFT-only), English 0.506 vs 0.505 |
| 4. Evaluation and ablations (Urdu ratio; CPT→SFT vs SFT-only) | `scripts/eval/`, `src/urdu_llm/eval/`, `configs/eval/`, `reports/` | ✅ bits-per-byte eval written and tested on the Mac; ⏳ Kaggle run, LLM-as-a-Judge, ratio ablations |
| 5. Report (4–6 pages) and Gradio demo | `reports/`, `demo/` | ⏳ |

## Conventions

- **Never edit `data/raw/`.** Each later stage writes a new folder plus a `manifest.json` (inputs, counts, checksums, seed).
- **Seed 417 everywhere**, matching Assignment 1.
- **Measure token counts and mix ratios with the Qwen2.5 tokenizer.** Store token IDs as `uint32`, because Qwen's vocabulary (151k) overflows `uint16`.
- **Use the same `normalize()`** (`src/urdu_llm/data/normalize.py`) on training data, eval sets, SFT data and demo input.
