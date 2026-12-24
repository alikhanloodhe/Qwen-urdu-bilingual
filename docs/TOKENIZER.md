# Urdu vocabulary extension (`tokenizer/qwen2.5-urdu-8k`)

## Why

Qwen2.5's byte-level BPE has 151,665 tokens, but only about 3,600 of them contain Arabic-script text. Urdu is split almost letter by letter:

- ہے takes 3 tokens.
- پاکستان takes 4 tokens.
- Only 125 of the ~4,900 most common Urdu words are a single token.

On the Assignment 1 test split (1,713 documents, 702,949 whitespace words):

| Tokenizer | Vocabulary | Tokens per Urdu word |
|---|---:|---:|
| Assignment 1 Urdu BPE (ours, trained from bytes) | 50,000 | 1.18 |
| o200k_base (GPT-4o) | 200,000 | 1.63 |
| **Qwen2.5** | 151,665 | **3.12** |
| **Qwen2.5 + 8,000 Urdu tokens (this folder)** | 159,665 | **1.34** |
| GPT-2 | 50,257 | 6.00 |

## Method

The extension is learned by `scripts/data/extend_tokenizer.py`, which continues Qwen's BPE training on our cleaned Urdu **train** text only:

1. Qwen's own NFC normalizer and pre-tokenizer split the text into pieces.
2. Each Urdu piece is encoded with Qwen's unchanged BPE.
3. New merges are learned greedily on top of those tokens and appended after Qwen's 151,387 merges.

Consequences:

- Text without Arabic script tokenizes exactly as before. English, code, Chinese and Hindi were checked.
- Every new merge actually fires.
- Merges are saved in frequency order, so a tokenizer of any size is a prefix of one run.

Why not reuse the Assignment 1 tokenizer directly:

- Its token IDs don't match Qwen's embeddings, so replacing Qwen's tokenizer with it would discard what the model has learned.
- Its merges were learned on raw bytes with a different pre-tokenizer. Appended to Qwen's, most of them would never match Qwen's segmentation.

### Choosing the size

Measured by `scripts/data/measure_tokenizer.py`; full numbers in `size_measurements.json`. "Rarest count" is how often the least frequent new token occurs in the Urdu train text.

| New tokens | A1 test tokens/word | FW2 val tokens/word | Rarest new token count |
|---:|---:|---:|---:|
| 0 | 3.12 | 3.12 | – |
| 2,000 | 1.61 | 1.54 | 9,748 |
| 4,000 | 1.45 | 1.39 | 4,025 |
| **8,000** | **1.34** | **1.27** | **1,404** |
| 16,000 | 1.27 | 1.20 | 421 |
| 32,000 | 1.22 | 1.16 | 113 |

We chose 8,000:

- It gives 94% of the 32k gain.
- Every new token occurs at least ~1,400 times, so none is left undertrained in a short CPT run.

### Effect on the data

| Pool | Qwen tokens | Extended tokens |
|---|---:|---:|
| Urdu train (A1 + FineWeb-2) | 258.6M | 109.8M (2.36× fewer) |
| English train | 109.0M | 109.0M |

Bytes per token on the held-out pools:

| Pool | Qwen | Extended |
|---|---:|---:|
| Urdu A1 val | 2.70 | 6.38 |
| Urdu FW2 val | 2.69 | 6.55 |
| English val | 4.71 | 4.71 |

The pools are in `data/processed_ur8k/`. They are rebuilt with:

```bash
python scripts/data/tokenize_pools.py --tokenizer tokenizer/qwen2.5-urdu-8k --out data/processed_ur8k/pools
```

### ID layout

The new tokens take IDs 151,665–159,664, after Qwen's 22 special tokens (151,643–151,664), which keep their IDs.

The `tokenizers` library assumes BPE IDs have no gaps. It renumbers special tokens that are missing from the BPE vocabulary, so the first build decoded one new token as `<|vision_start|>`. The fix lists the special tokens in the BPE vocabulary at their own IDs. `tests/test_tokenizer_ext.py` checks this.

## Model side (`src/urdu_llm/cpt/vocab.py`)

**Embedding initialization**

- The tied embedding matrix grows to 159,680 rows, padded to a multiple of 64.
- Each new row starts as the mean of the Qwen rows of the pieces it replaces. That is 3.1 pieces on average.

Before any training (8 eval blocks; bits per byte, which compares fairly across tokenizers):

| Model | Urdu A1 val bpb | English val bpb |
|---|---:|---:|
| Qwen2.5-0.5B | 1.441 | 0.833 |
| Extended, mean of pieces | 1.853 | 0.834 |
| Extended, mean of all embeddings | 3.213 | 0.833 |

Mean-of-pieces initialization leaves English unaffected and starts Urdu far closer than the "neutral" mean-of-all initialization.

**Two stages**

1. **Embeddings only** (`configs/cpt/ur8k_stage1_embed.yaml`). Only the 8,000 new rows learn; their gradient is masked to zero everywhere else. Weight decay is off, so the frozen rows aren't decayed. All original weights are frozen, so English cannot drift.
2. **Full CPT** from stage 1's model (`ur8k_stage2_main.yaml`, `ur8k_ablation_ur*.yaml`).

**Evaluation**

`metrics.jsonl` and `summary.json` report `eval_<pool>_bpb` next to the loss and perplexity. Perplexity is not comparable across tokenizers; bits per byte is.

## Throughput (Mac M4 Pro, MPS bf16, seq_len 1024, gradient checkpointing)

| Stage | Micro-batch | Tokens/s |
|---|---:|---:|
| Embeddings only | 2 | 1,549 |
| Embeddings only | 4 | 1,244 |
| Full CPT (extended vocabulary) | 1 | 1,192 |
| Full CPT (extended vocabulary) | 2 | 1,223 |

Freezing the weights makes stage 1 only ~30% faster. The gradient must still flow back through all 24 layers to reach the input embeddings.
