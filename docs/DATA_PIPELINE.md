# CPT data pipeline

This document covers how the raw sources in [DATA_SOURCES.md](DATA_SOURCES.md) become the CPT training mixes. All numbers are from the run of 2026-12-24 (seed 417), and the exact values are in each stage's `manifest.json`.

```text
data/raw/                     (read-only)
  └─ scripts/data/clean_corpus.py    → data/interim/{urdu,english}/{train,val,test}.jsonl + audit/
       └─ scripts/data/tokenize_pools.py  → data/processed/pools/<pool>.bin (uint32) + .idx.npy
            └─ scripts/data/build_mix.py      → data/processed/mixes/<mix>/index.npy
```

Rebuild everything with these commands (about 3 minutes on the M4 Pro):

```bash
python scripts/data/clean_corpus.py
python scripts/data/tokenize_pools.py
python scripts/data/build_mix.py configs/data/mixes/*.yaml
python -m pytest tests/
```

## Stage 1: cleaning (`clean_corpus.py`)

Code: `src/urdu_llm/data/{clean,dedup,normalize}.py`.

### Urdu steps

The Urdu data is A1 train/val/test plus FineWeb-2. It goes through these steps in order:

1. **Encoding fixes and normalization.**
   - Repair the mojibake `و¿`→`ؤ` and `ہ¿`→`ۂ` (708 docs).
   - Expand Arabic presentation-form glyphs (14,903 docs).
   - Apply the A1 normalizer `normalize()`: NFC; Arabic→Urdu letters (ي→ی, ك→ک, ه→ہ); remove tatweel and invisible characters but keep ZWNJ; Urdu/Arabic digits → ASCII; collapse whitespace.
   - Drop lines that contain U+FFFD (106 docs).
2. **Exact dedup.** A1 was already exact-deduplicated, so this removed only 25 FineWeb-2 docs. Priority order is test > val > train.
3. **Near dedup and decontamination.**
   - Method: MinHash-LSH with FineWeb settings: word 5-grams, 14 bands × 8 rows, candidates confirmed at estimated Jaccard ≥ 0.75.
   - Within a cluster, keep the longest copy. This removed 1,276 docs.
   - If a cluster contains a val/test doc, keep the eval docs and **drop every train doc in it**. This removed 125 train docs, so the Urdu perplexity sets are not leaked into training.
4. **Corpus-aware boilerplate removal.** A line counts as boilerplate if its document frequency is high:
   - a line of ≥ 4 words that appears in ≥ 5 docs;
   - any line that appears in ≥ 200 docs.

   Rules:
   - Sentence-like boilerplate is always removed: BBC copyright notices, the ہم سب disclaimer, "comments are not endorsed" notices.
   - Short heading-like lines (≤ 6 words, no sentence punctuation) are removed only at the top or bottom of a page, or inside a run of other boilerplate lines. This removes navigation menus but keeps Wikipedia section headings such as تاریخ and ابتدائی زندگی (50,106 heading occurrences kept).
   - Site-name suffixes on title lines are stripped: "… - BBC News اردو", "… - ہم سب", "… - آزاد دائرۃ المعارف، ویکیپیڈیا" (8,382 docs). A duplicated title line is also removed (3,172 docs).
   - Total: 293,491 lines removed.
5. **Quality filters.** Each doc is checked in this order, and the first failure decides the reason:

   | Filter | Rule | Docs removed |
   |---|---|---|
   | Length | < 50 words | 3,084 |
   | Script | Arabic-script letters < 65% of letters (same as A1) | 89 |
   | Urdu function words | < 8% of words in a 20-word list (کے کی کا ہے میں …) | 1,634 |
   | Repetition | > 30% duplicate lines (Gopher-style) | 74 |
   | Teaser pages | ≥ 40% of lines are "…"-ended teasers (A1 rule) | 206 |

   - The function-word filter is the Urdu-vs-Persian/Arabic/Punjabi check. It also removes bare lists and tables.
   - The 8% threshold was set from the corpus distribution: the 1st percentile is 0.07 for A1 and 0.15 for FineWeb-2.
   - No separate language-ID model is used, because every upstream source already ran one: CC-Net fastText for CC-100 and GlotLID for FineWeb-2.
6. **Second exact dedup** after cleaning (1 doc). Then **1% of FineWeb-2 is held out** as an extra Urdu validation set.

The same filters also apply to A1 val/test, which lose about 3% of their docs (mostly lists and stubs). The cleaned val/test sets are therefore **not identical to Assignment 1's**. They are the ones all our models are evaluated on.

### English steps

The English data is FineWeb-Edu. It is already heavily filtered upstream, so it gets only light processing:
- NFC and whitespace cleanup;
- drop docs under 50 words or containing U+FFFD;
- exact and near dedup (67 docs);
- hold out 1% as the English validation set.

### Audit trail

`data/interim/audit/cleaning_audit.json` holds:
- the most frequent removed boilerplate lines and site suffixes;
- near-duplicate clusters;
- 15 samples per rejection reason.

The samples were checked by hand. For example, low-script-ratio rejections are bilingual Quran or poetry pages with English translations, and wiki tables whose cell markup repeats.

### Results

| Pool | Docs | Qwen2.5 tokens |
|---|---|---|
| `ur_a1_train` | 161,752 | 198.3M |
| `ur_fw2_train` | 37,322 | 60.3M |
| `en_fwedu_train` | 107,761 | 109.0M |
| `ur_a1_val` / `ur_a1_test` | 1,653 / 1,653 | 2.09M / 2.09M |
| `ur_fw2_val` | 377 | 0.53M |
| `en_fwedu_val` | 1,088 | 1.21M |

Before cleaning, the Urdu sources had ≈ 271M tokens (A1 train 207.5M plus FineWeb-2 61.5M plus val/test). The cleaned Urdu training pool has **258.6M tokens**.

## Stage 2: token pools (`tokenize_pools.py`)

- Every doc is tokenized with the Qwen2.5-0.5B tokenizer, with no special tokens, and followed by `<|endoftext|>` (id 151643).
- Each pool is one flat `uint32` array (`.bin`) plus document start offsets (`.idx.npy`).
- Train pools are written in a seeded random doc order. Val/test pools keep their original order.

## Stage 3: mixes (`build_mix.py`, `configs/data/mixes/`)

- A pool is cut into non-overlapping 1,024-token blocks. Documents are packed and separated by EOS.
- A mix is an index of `(pool, block)` pairs. Blocks are sampled without replacement and shuffled.
- Within a language, blocks are drawn from each pool in proportion to its size. That works out to Urdu ≈ 77% A1 and 23% FineWeb-2.

| Mix | Tokens | Urdu : English | Pool fraction used (Urdu / English) |
|---|---|---|---|
| `main_ur75` (main CPT run) | 200M | 75 : 25 | 58% / 46% |
| `ablation_ur50` | 40M | 50 : 50 | 7.7% / 18% |
| `ablation_ur75` | 40M | 75 : 25 | 11.6% / 9.2% |
| `ablation_ur90` | 40M | 90 : 10 | 13.9% / 3.7% |
| `ablation_ur100` | 40M | 100 : 0 | 15.5% / – |

**Mixes are nested.** Each pool's blocks are permuted once, with a seed that depends only on the pool name, and every mix takes a prefix of that permutation. So:
- The Urdu blocks of the 50% mix are a subset of the 75% mix's, which are a subset of the 90% mix's.
- English is nested the other way round.
- Ratio ablations differ only in the ratio, not in which documents were sampled. This is checked by `tests/test_data.py`.

Training reads a mix with `urdu_llm.data.mix.MixedBlockDataset(mix_dir)`. Perplexity on a val/test pool uses `PoolBlockDataset(pools_dir, name, seq_len)`.

## Not done here (deferred)

- **CC-100 spare volume** (`data/raw/cc100_ur`, 2.25B tokens) is not used. The main mix needs only 58% of the cleaned Urdu pool. If it is ever added, it must go through the same decontamination: about 880 A1 val and 870 test docs have copies in it.
- **Decontaminating the SFT and LLM-judge prompts** against the CPT corpus will happen when those sets exist.

## Conventions

- **Never edit `data/raw/`.** Each later stage writes a new folder plus a `manifest.json` (inputs, counts, checksums, seed).
- **Seed 417 everywhere**.
- **Measure token counts and mix ratios with the Qwen2.5 tokenizer.** Store token IDs as `uint32`, because Qwen's vocabulary (151k) overflows `uint16`.
- **Use the same `normalize()`** (`src/urdu_llm/data/normalize.py`) on training data, eval sets, SFT data and demo input.
