# Data sources

Every dataset used for continual pre-training (CPT), with where it came from, its licence, the exact version and what it contains. Use this for the report's dataset section and the data card.

- Token counts use the **Qwen2.5 tokenizer** (`Qwen/Qwen2.5-0.5B`) without special tokens.
- All sizes are **raw**, before the project's cleaning and deduplication. For how the sources are cleaned and mixed, and the cleaned sizes (258.6M Urdu and 109.0M English training tokens), see [DATA_PIPELINE.md](DATA_PIPELINE.md).

## Summary

| # | Source | Language | Role in CPT | Location | Documents | Qwen tokens | Size |
|---|---|---|---|---|---:|---:|---:|
| 1 | Assignment 1 corpus (Wikipedia + CC-100 + COUNTER) | Urdu | Main Urdu pool; val/test become the Urdu perplexity sets | `data/raw/a1_corpus/` | 171,271 | ≈ 212M (train ≈ 207.5M, val 2.2M, test 2.2M) | 577 MB |
| 2 | CC-100 Urdu, full release | Urdu | Spare Urdu volume (2.1M docs not yet used) | `data/raw/cc100_ur/ur.txt` | 2,256,299 | ≈ 2.25B (est.) | 6.1 GB |
| 3 | FineWeb-2 `urd_Arab` subset | Urdu | Newer, more varied Urdu web text | `data/raw/fineweb2_urd/` | 38,000 | 61.5M | 180 MB |
| 4 | FineWeb-Edu `sample-10BT` subset | English | English replay buffer (20–30% of the mix) and English held-out set | `data/raw/fineweb_edu/` | 109,000 | 110.3M | 549 MB |

**Redistribution:** keep every corpus inside the course. CC-100 and COUNTER text carry mixed or non-commercial rights. Publish model weights only, never the corpora.

---

## 1. Assignment 1 Urdu corpus

| Field | Value |
|---|---|
| What it is | The frozen, cleaned corpus our group built for CS 417 Assignment 1 (release `final-cleanup-v3`, frozen 2026-10-11) |
| Format | UTF-8 text with `<|endoftext|>` after each document; split by document with seed 417 |
| Splits | train 167,855 docs, val 1,703, test 1,713 |
| Already applied | Our `normalize()` (Urdu letter/digit mapping, NFC, presentation-form expansion, invisible characters removed, ZWNJ kept), Wikipedia tail and markup removal, <50-word filter, Arabic-script ratio ≥ 0.65, exact deduplication |
| Full provenance | `docs/reference/assignment1/Urdu-BPE-Tokenizer/DATA_CARD.md` and `docs/DATA_AUDIT.md` |
| SHA-256 | train `27de930b…f11a`, val `6cbc9da0…0153`, test `a1320e80…587e` |

It combines four upstream sources:

| Upstream source | URL | Licence / terms | Final docs | Clean bytes |
|---|---|---|---:|---:|
| Urdu Wikipedia snapshot `20231101.ur` | https://huggingface.co/datasets/wikimedia/wikipedia | CC BY-SA 3.0 / GFDL | 82,480 | 221.9 MB |
| Urdu Wikipedia, live pages scraped by us (2026-10-11) | https://ur.wikipedia.org/ | CC BY-SA 4.0 | 936 | 60.6 MB |
| CC-100 Urdu, the first ~91k documents of the file | https://data.statmt.org/cc-100/ | Common Crawl terms; underlying site rights vary; course-only | 87,284 | 291.4 MB |
| COUNTER (news) | https://ucrel.lancs.ac.uk/textreuse/counter.php | CC BY-NC-SA 4.0, academic use | 571 | 1.1 MB |

Known issues in the raw release, measured 2026-12-23. The first three are fixed by our cleaning pass ([DATA_PIPELINE.md](DATA_PIPELINE.md)); the genre limitation remains:
- **No near-duplicate removal**, and only a script-ratio check instead of real language ID.
- **Long boilerplate lines remain:** BBC copyright footer, BBC cookie notice, the ہم سب disclaimer. 16,041 distinct lines appear in 5 or more documents, and 3,372 titles still carry site names.
- **342 instances of the `و¿` encoding error** (should be `ؤ`).
- **Genre:** about 49% encyclopedia, 51% web/news. Little literature, conversation or Roman Urdu.

## 2. CC-100 Urdu, full release

| Field | Value |
|---|---|
| URL | https://data.statmt.org/cc-100/ur.txt.xz (dataset card: https://huggingface.co/datasets/cc100) |
| Publisher | Statistical Machine Translation group, University of Edinburgh, built with Facebook's CC-Net from 2018 Common Crawl snapshots |
| Licence / terms | The publisher claims no ownership of the text; Common Crawl terms apply and underlying website rights vary. Course-only use. |
| Acquired | During Assignment 1 (file dated 2026-10-11) |
| Size | 6,122,398,758 bytes, 27.95M lines, 2,256,299 documents (separated by blank lines) |
| SHA-256 | `5e1adeb0d8eb79edc3cedda14e891b5458d2e65cbddf3c62de30f0f8cf247ffe` |
| Measured | 3.11 Qwen tokens/word; 3.4% exact-duplicate docs; about 38% of sampled lines are repeats (boilerplate); 0.34% of lines mostly non-Urdu |
| Noise | `و¿` encoding errors, `U+FFFD`, Arabic ي/ك/ه, three digit systems, LRM/RLM/BOM characters |

> ⚠️ **Overlap with the evaluation sets:** about 880 Assignment 1 val documents and 870 test documents have copies spread throughout this file. Any extra text drawn from `ur.txt` must exclude near-duplicates of the val/test sets, or the Urdu perplexity results will be contaminated.

## 3. FineWeb-2 Urdu (`urd_Arab`)

| Field | Value |
|---|---|
| URL | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (config `urd_Arab`); paper https://arxiv.org/abs/2506.20920 |
| Licence / terms | ODC-By 1.0; use is also subject to Common Crawl's Terms of Use |
| Revision | `af9c13333eb981300149d5ca60a8e9d659b276b9` |
| Acquired | 2026-12-24, with `scripts/data/download_hf_subset.py`, seed 417, target 60M tokens |
| Sampling | 38 of 4,810 parquet row groups (1,000 docs each), chosen at random across both training shards. The list is in `manifest.json`. |
| Contents | 38,000 docs, 61,467,555 Qwen tokens, median 909 tokens/doc |
| Spread | 90 Common Crawl dumps, 2013–2024 (mostly 2019–2023); 4,055 domains |
| Top domains | dailypakistan.com.pk, jang.com.pk, urdu.arynews.tv, express.pk, urdupoint.com, urdu.siasat.com, urduvoa.com |
| Upstream filtering | GlotLID language ID (our sample's minimum score is 0.847), deduplication and quality filters by the FineWeb-2 pipeline |
| SHA-256 | `fe95b7a4eda5fb6cf71b1655502efb3d7062164bcd47898336182d5e38232e44` |
| Caveats | Still mostly news. Same noise patterns as CC-100 (457 `U+FFFD`, 320 `و¿`, unnormalized Arabic letters). Both datasets come from Common Crawl, so deduplicate against sources 1–2 and the eval sets. |

## 4. FineWeb-Edu (`sample-10BT`)

| Field | Value |
|---|---|
| URL | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu (config `sample-10BT`) |
| Licence / terms | ODC-By 1.0; use is also subject to Common Crawl's Terms of Use |
| Revision | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Acquired | 2026-12-24, with `scripts/data/download_hf_subset.py`, seed 417, target 110M tokens |
| Sampling | 109 of 9,673 row groups, chosen at random across all 14 shards. The list is in `manifest.json`. |
| Contents | 109,000 docs, 110.3M Qwen tokens, median 613 tokens/doc |
| Spread | Crawl years 2013–2024; 72,141 domains, none above 1% of docs (top: en.wikipedia.org, reference.com, britannica.com) |
| Quality | Upstream educational-quality score ≥ 2.52 (median 2.91); English language-ID score ≥ 0.65 |
| SHA-256 | `f792b05327e9e44b2fe9268efaaaa531b6d285d10f34840a276a67f78b0f2f49` |
| Planned use | ≈ 1M tokens held out for English perplexity (the forgetting check); the rest is the replay pool. That covers a 25% share of a 200M-token run plus the Experiment 1 mixes. |

To re-download sources 3 and 4 exactly:

```bash
python scripts/data/download_hf_subset.py --repo HuggingFaceFW/fineweb-2 --prefix data/urd_Arab/train \
    --target-tokens 60000000 --out data/raw/fineweb2_urd
python scripts/data/download_hf_subset.py --repo HuggingFaceFW/fineweb-edu --prefix sample/10BT \
    --target-tokens 110000000 --out data/raw/fineweb_edu
```

The seed fixes which row groups are taken. The script reads the latest revision of each dataset, so for a bit-identical result, check that the printed revision matches the one above.

---

## Considered but not used for CPT

| Source | Decision | Reason |
|---|---|---|
| XL-Sum Urdu (BBC Urdu articles + summaries), https://huggingface.co/datasets/csebuetnlp/xlsum | **Reserved for SFT and evaluation** | Using it in CPT would contaminate the summarization prompts in the LLM-as-a-Judge set. CC BY-NC-SA 4.0. |
| English Wikipedia `20231101.en` | Optional later | FineWeb-Edu already includes Wikipedia and is broader |
| Rana Printers Urdu Literature Corpus (Mozilla Data Collective) | Optional | The only open literature source found, but only ~1.7M tokens; CC BY-NC 4.0 |
| Makhzan | Excluded | Text under standard copyright |
| Urdu News 1M | Excluded | Damaged letters and punctuation (found during Assignment 1) |
| OSCAR | Excluded | Access was blocked when tested in Assignment 1 |
| UrduLM 33 GB corpus | Not used | No public download could be confirmed |
