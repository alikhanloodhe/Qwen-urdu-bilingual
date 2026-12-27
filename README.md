# Bilingual Urdu–English compact LM: CPT + SFT on Qwen2.5-0.5B

CS 417 semester group project. We adapt `Qwen/Qwen2.5-0.5B` into a bilingual (Urdu–English) instruction-following assistant in two stages:

1. **Continual pre-training (CPT):** an 8,000-token Urdu vocabulary extension, then full fine-tuning on 140M tokens: 75% Urdu, 25% English replay.
2. **Supervised fine-tuning (SFT):** 39.8k ChatML conversations in Urdu and English.

We then compare it with the base model and `Qwen2.5-0.5B-Instruct`. The brief is in `docs/reference/semester_project_brief.pdf` (not in git).

## Results at a glance

| | Qwen2.5-0.5B | Qwen2.5-0.5B-Instruct | SFT only | **CPT → SFT (ours)** |
|---|---|---|---|---|
| Urdu word perplexity, A1 test (lower is better) | 2,385 | 2,842 | 575 | **102** (64 after CPT, before SFT) |
| English word perplexity, FineWeb-Edu val | **31.4** | 33.5 | 38.6 | 39.3 (32.4 after CPT, before SFT) |
| LLM-judge score out of 10, 70 held-out prompts | 1.38 | 2.46 | 3.06 | **4.55** |
| Replies in the requested language | 63% | 83% | 99% | **100%** |

- **Experiment 1 (Urdu share in CPT, 50–100%):** Urdu improves by ever smaller steps; English holds up to 75% Urdu, slips 0.5% at 90% and worsens 2.9% with no replay.
- **Experiment 2 (CPT → SFT vs SFT only):** +1.49 judge points, 95% CI [0.91, 2.10]; +2.18 on Urdu replies, +0.81 on English.
- **Main failure:** confident factual errors and unfaithful Urdu summaries.

**Weights** (fp16, CC BY-NC-SA 4.0, public on the Hugging Face Hub):
- [alikhanlodhi/qwen2.5-0.5b-urdu-bilingual](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-bilingual): CPT → SFT, the final model
- [alikhanlodhi/qwen2.5-0.5b-urdu-sft-only](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-sft-only): SFT on the base model (Experiment 2 baseline)
- [alikhanlodhi/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-cpt): after CPT, before SFT (not a chat model)

**Data availability:** the CPT corpus (our Assignment 1 Urdu corpus plus FineWeb-2 and FineWeb-Edu subsets) and its token pools are not published, because parts of the source text carry non-commercial or mixed rights; they stay within the course. [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists every source with checksums. The SFT mix and the judge prompts are rebuilt by the scripts from public Hugging Face datasets.

## Repository layout

```text
configs/            Settings files, so experiments differ only in config, not code
  data/             Source paths (sources.yaml) and CPT mixes (mixes/*.yaml)
  cpt/  sft/  eval/ One file per run (main run, ablations, Mac debug run)
src/urdu_llm/       All reusable code (importable package)
  data/             Normalize, clean, deduplicate, tokenize/pack, mix
  cpt/  sft/        Training code (Hugging Face transformers Trainer; full fine-tuning, no LoRA)
  eval/             Perplexity, generation, LLM-as-a-Judge
  utils/            Device/precision detection, I/O, seeding
scripts/            Command-line entry points that call src/ (run on Mac or Kaggle)
notebooks/          Analysis notebooks (figures for the report) and kaggle/ runner notebooks
data/               Not in git; see data/README.md
  raw/              Downloaded or collected sources, never edited
  interim/          Cleaned and deduplicated text per source
  processed/        Token pools (uint32) and mix indices: what goes to Kaggle
outputs/            Not in git: checkpoints, logs, eval generations
reports/            Technical report and figures/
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

**With the Urdu-extended tokenizer** (the runs behind every reported result; see [docs/TOKENIZER.md](docs/TOKENIZER.md)), every machine uses the same configs and data in `data/processed_ur8k/`:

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

**Run evaluation: LLM-as-a-Judge** (rubric and judges: `configs/eval/judge.yaml`; method: `src/urdu_llm/eval/judge.py`):

```bash
python scripts/eval/build_judge_prompts.py      # 70 held-out prompts from test splits the SFT mix never saw
python scripts/eval/generate_replies.py         # replies of all 4 models, same ChatML prompt and sampling
python scripts/eval/calibrate_judges.py         # check candidate judges on replies of known quality
python scripts/eval/run_judge.py                # both judges, both reply orders -> outputs/eval/judge/report.md
python scripts/eval/run_judge.py --report-only  # rebuild the report from cached judge responses
```

- **Judges:** two free models from different families (INTELLECT-4 via OpenRouter, gpt-oss-120b via Groq). Put `OPENROUTER_API_KEY` and `GROQ_API_KEY` in `.env`, which is not in git.
- **Caching:** judge responses are cached, so a run that hits a daily limit continues where it stopped.
- **Replies on Kaggle:** `python scripts/kaggle/push_kernel.py --task eval_generate --user <user> --after sft_both` ([notebooks/kaggle/eval_generate.ipynb](notebooks/kaggle/eval_generate.ipynb)).

**Human check of the judges** (optional; needs `pip install openpyxl`):

```bash
python scripts/eval/make_rating_sheet.py        # 20 prompts x 4 anonymised replies -> outputs/eval/human/rating_sheet.xlsx
python scripts/eval/human_agreement.py outputs/eval/human/rating_sheet_<rater>.xlsx ...   # agreement with the judges
```

Do not give raters `rating_key.json`, which says which reply came from which model.

**Run the demo:**

```bash
pip install -r requirements.txt torch   # the demo needs torch, transformers and gradio
python demo/app.py                      # http://127.0.0.1:7860
```

- **Weights:** the demo uses local weights in `outputs/` when present. Otherwise it downloads the published copies from the Hugging Face Hub (about 1 GB per model, on first use).
- **Tabs:** one tab chats with the model picked in the sidebar. The other compares two models side by side: ours, SFT only, or Qwen2.5-0.5B-Instruct.
- **Other models:** `--model "Name=<folder or hub id>"` loads any other model, and `--share` creates a temporary public link.

## Workflow and status

| Stage | Output | Status |
|---|---|---|
| 1a. Collect data | `data/raw/` (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)) | ✅ done |
| 1b. Clean, deduplicate, decontaminate | `data/interim/` (see [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)) | ✅ done |
| 1c. Tokenize into pools, build mixes | `data/processed/` | ✅ done: 258.6M Urdu + 109M English tokens |
| 2a. CPT training code | `scripts/cpt/`, `src/urdu_llm/cpt/`, `configs/cpt/` | ✅ done: smoke, resume and precision checks pass on the Mac |
| 2b. Urdu vocabulary extension (+8,000 tokens: 3.12 → 1.34 tokens per Urdu word) | `tokenizer/qwen2.5-urdu-8k`, `data/processed_ur8k/` (see [docs/TOKENIZER.md](docs/TOKENIZER.md)) | ✅ done |
| 2c. CPT runs: stage 1 (new embeddings only), stage 2 (full), ratio ablations | `notebooks/kaggle/cpt_train.ipynb` (Kaggle notebooks `urdu-cpt-stage1`, `urdu-cpt-stage2`, `urdu-cpt-ablation-ur50/75/90/100`) | ✅ done: Urdu A1 val 1.44 → 0.743 bits per byte, English +0.2%; all four ablations (50, 75, 90, 100% Urdu) finished |
| 3. SFT (ChatML): data mix, training code, Kaggle runner | `data/sft/`, `scripts/sft/`, `src/urdu_llm/sft/`, `configs/sft/` (see [docs/SFT_DATA.md](docs/SFT_DATA.md)) | ✅ done: both arms trained on Kaggle (`urdu-sft-both`); SFT val Urdu bits per byte 0.471 (CPT→SFT) vs 0.603 (SFT-only), English 0.506 vs 0.505 |
| 4. Evaluation and experiments | `scripts/eval/`, `src/urdu_llm/eval/`, `configs/eval/` | ✅ done: held-out bits per byte and perplexity for 5 models, LLM-as-a-Judge on 70 prompts, Experiments 1 and 2. Human rating sheet built, not yet rated |
| 5. Weights, report and demo | Hugging Face Hub, `reports/`, `demo/` | ✅ done: 3 public model repos, final technical report, Gradio demo |

## Conventions

- **Never edit `data/raw/`.** Each later stage writes a new folder plus a `manifest.json` (inputs, counts, checksums, seed).
- **Seed 417 everywhere**, matching Assignment 1.
- **Measure token counts and mix ratios with the Qwen2.5 tokenizer.** Store token IDs as `uint32`, because Qwen's vocabulary (151k) overflows `uint16`.
- **Use the same `normalize()`** (`src/urdu_llm/data/normalize.py`) on training data, eval sets, SFT data and demo input.
