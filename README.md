# Bilingual Urdu–English compact LM: CPT + SFT on Qwen2.5-0.5B

We adapt [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) into a bilingual (Urdu–English) instruction-following assistant that runs on a laptop. The model replies in Urdu when asked in Urdu and in English when asked in English. This is a CS 417 (Large Language Models) semester group project.

The pipeline has three steps, all trained on free Kaggle GPUs (2 × T4):

1. **Tokenizer extension:** 8,000 new Urdu tokens, which cut Urdu from 3.12 to 1.34 tokens per word.
2. **Continual pre-training (CPT):** stage 1 trains only the new embeddings. Stage 2 is full fine-tuning on 140M tokens: 75% Urdu and 25% English replay to prevent forgetting.
3. **Supervised fine-tuning (SFT):** 39.8k ChatML conversations in Urdu and English.

## Results

| | Qwen2.5-0.5B | Qwen2.5-0.5B-Instruct | SFT only | **CPT → SFT (ours)** |
|---|---|---|---|---|
| Urdu bits per byte, held-out (lower is better) | 1.341 | 1.371 | 1.095 | **0.797** (0.718 after CPT, before SFT) |
| English bits per byte, held-out | **0.805** | 0.820 | 0.854 | 0.857 (0.813 after CPT, before SFT) |
| Urdu word perplexity, held-out (lower is better) | 2,385 | 2,842 | 575 | **102** (64 after CPT, before SFT) |
| English word perplexity, held-out | **31.4** | 33.5 | 38.6 | 39.3 (32.4 after CPT, before SFT) |
| LLM-judge score out of 10, 70 held-out prompts | 1.38 | 2.46 | 3.06 | **4.55** |
| Replies in the requested language | 63% | 83% | 99% | **100%** |

- **Urdu share in CPT (50–100%):** Urdu improves by ever smaller steps. English holds up to 75% Urdu, slips 0.5% at 90% and worsens 2.9% with no replay.
- **CPT → SFT vs SFT only:** +1.49 judge points, 95% CI [0.91, 2.10]. The gain is +2.18 on Urdu replies and +0.81 on English.
- **Limitations:** confident factual errors and unfaithful Urdu summaries. A 0.5B model stores few facts.

The judges are two free LLMs from different model families (INTELLECT-4 and gpt-oss-120b). Each scores every reply in two orders, and every comparison above comes with a paired bootstrap interval.

The full method, training curves, experiment tables and failure analysis are in the **[technical report (PDF)](reports/technical_report.pdf)**.

## Models

All weights are fp16 and public on the Hugging Face Hub:

| Repo | What it is |
|---|---|
| [alikhanlodhi/qwen2.5-0.5b-urdu-bilingual](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-bilingual) | **Final model:** CPT → SFT |
| [alikhanlodhi/qwen2.5-0.5b-urdu-sft-only](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-sft-only) | SFT on the original base model (baseline) |
| [alikhanlodhi/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-cpt) | After CPT, before SFT (a text-completion model, not a chat model) |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "alikhanlodhi/qwen2.5-0.5b-urdu-bilingual"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

messages = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "پاکستان کی قومی زبان کون سی ہے؟"}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=256)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Demo

A Gradio app has two tabs. One chats with a model picked in the sidebar. The other compares two models side by side: ours, SFT only, or Qwen2.5-0.5B-Instruct. A short recording is in [demo/demo_video.mp4](demo/demo_video.mp4).

```bash
pip install -r requirements.txt torch
python demo/app.py          # http://127.0.0.1:7860
```

The app uses local weights in `outputs/` when present. Otherwise it downloads the published models from the Hub on first use, about 1 GB each. Use `--model "Name=<folder or hub id>"` to add any other model and `--share` for a temporary public link.

## Installation

Python 3.10 or newer. On a Mac or a Linux machine:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt torch
uv pip install -e .
python -m pytest tests/      # unit tests
```

On Kaggle, the notebooks in [notebooks/kaggle/](notebooks/kaggle/) install the repo themselves.

## Reproducing the results

Every run is set by a YAML file in `configs/`, so experiments differ only in config, not code. Each run writes `metrics.jsonl`, `run_info.json` (with the git commit and precision) and `summary.json`.

**1. Data** ([docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)): cleaning, MinHash deduplication, removal of test-set overlaps, token pools and mixes.

```bash
python scripts/data/download_hf_subset.py --repo HuggingFaceFW/fineweb-edu --prefix sample/10BT \
    --target-tokens 110_000_000 --out data/raw/fineweb_edu            # English replay; FineWeb-2 Urdu likewise
python scripts/data/clean_corpus.py
python scripts/data/tokenize_pools.py --tokenizer tokenizer/qwen2.5-urdu-8k --out data/processed_ur8k/pools
python scripts/data/build_mix.py configs/data/mixes/main_ur75_8k.yaml configs/data/mixes/ablation_ur*.yaml \
    --pools data/processed_ur8k/pools --out data/processed_ur8k/mixes
```

The extended tokenizer is in [tokenizer/qwen2.5-urdu-8k](tokenizer/qwen2.5-urdu-8k). [docs/TOKENIZER.md](docs/TOKENIZER.md) explains how it was built (`scripts/data/extend_tokenizer.py`) and why 8k tokens.

**2. CPT:**

```bash
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_stage1_embed.yaml                 # stage 1: new embeddings only
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_stage2_main.yaml --resume auto    # stage 2: full CPT
python scripts/cpt/train_cpt.py --config configs/cpt/ur8k_ablation_ur90.yaml \
    --set model=<stage-1 final>                                                              # one Urdu-share ablation
```

- **Two GPUs:** launch with `torchrun --nproc_per_node 2`.
- **Resuming:** `--resume auto` continues from the newest checkpoint, so one run can span several 12-hour Kaggle sessions.
- **Precision:** T4 GPUs have no bf16, so training uses fp16 with fp32 master weights. `scripts/cpt/check_precision.py` checks this on a new GPU type.

**3. SFT** ([docs/SFT_DATA.md](docs/SFT_DATA.md)):

```bash
python scripts/data/build_sft_mix.py                                 # downloads and filters the public SFT datasets
python scripts/sft/train_sft.py --config configs/sft/cpt_sft.yaml    # CPT -> SFT (ours)
python scripts/sft/train_sft.py --config configs/sft/sft_only.yaml   # SFT on the base model
```

**4. Evaluation:**

```bash
python scripts/eval/eval_ppl.py --config configs/eval/ppl.yaml       # held-out bits per byte and perplexity, 5 models
python scripts/eval/ppl_report.py --config configs/eval/ppl.yaml     # tables with bootstrap intervals
python scripts/eval/build_judge_prompts.py                           # 70 prompts from test splits SFT never saw
python scripts/eval/generate_replies.py                              # replies of all 4 chat models
python scripts/eval/run_judge.py                                     # two LLM judges -> outputs/eval/judge/report.md
```

- **Why bits per byte:** the models use different tokenizers, so perplexity is reported per byte and per word. Per-token perplexity is not comparable across tokenizers.
- **Judge API keys:** the judges need `OPENROUTER_API_KEY` and `GROQ_API_KEY` in a `.env` file. Both judges are free models.
- **Human check:** `scripts/eval/make_rating_sheet.py` and `human_agreement.py` compare people's scores with the judges'.

**On Kaggle:** with the Kaggle CLI logged in, `python scripts/kaggle/push_kernel.py --task <task>` pushes and starts a runner notebook. The tasks are `stage1`, `stage2`, `ablation_ur50/75/90/100`, `sft_both`, `eval_ppl` and `eval_generate`. `--help` lists its options.

## Repository structure

```text
configs/     YAML settings for every data mix, training run and evaluation
src/urdu_llm/  The package: data (normalize, clean, dedup, mix), cpt, sft, eval (perplexity, judge), utils
scripts/     Command-line entry points that call src/
notebooks/   Kaggle runner notebooks
tokenizer/   The Urdu-extended Qwen2.5 tokenizer (+8k tokens)
demo/        Gradio chat demo
reports/     Technical report (PDF)
docs/        Data sources, data pipeline, tokenizer and SFT data notes
tests/       Unit tests
data/, outputs/   Not in git: datasets, checkpoints, logs and evaluation outputs
```

## Data availability

The CPT corpus is not published, because parts of the source text carry non-commercial or mixed rights. It combines our Assignment 1 Urdu corpus with FineWeb-2 Urdu and FineWeb-Edu subsets. [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists every source with checksums. The SFT mix and the judge prompts are rebuilt by the scripts from public Hugging Face datasets.

## License

The model weights are released under **CC BY-NC-SA 4.0**, because some of the training data (XL-Sum, Alpaca-derived sets) is licensed for non-commercial use only. The base model, Qwen2.5-0.5B, is Apache 2.0.

## Acknowledgements

- [Qwen2.5](https://arxiv.org/abs/2412.15115) for the base model and tokenizer.
- [FineWeb, FineWeb-2 and FineWeb-Edu](https://arxiv.org/abs/2406.17557) for Urdu and English text.
- The SFT data comes from urdu-instruct, Aya, Urdu Alpaca, Alpaca-cleaned, Dolly-15k, OpenAssistant and XL-Sum.
- The English replay recipe follows Ibrahim et al. (2024), *Simple and Scalable Strategies to Continually Pre-train Large Language Models*.
