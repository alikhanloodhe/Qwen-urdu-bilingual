# data/

This folder is not in git: it is large and holds mixed-rights text that must stay inside the course. Sources, licences and checksums are documented in [../docs/DATA_SOURCES.md](../docs/DATA_SOURCES.md).

There are three stages. Each one reads the previous stage and writes new files, so there is always exactly one raw copy and one clean copy.

| Folder | Contents | Rule |
|---|---|---|
| `raw/` | Data exactly as downloaded or collected | **Read-only.** Never edit; re-download with `scripts/data/download_hf_subset.py` |
| `interim/` | Per-source cleaned text: normalized, boilerplate removed, language-filtered, deduplicated, decontaminated | Rebuildable from `raw/` with the cleaning scripts |
| `processed/` | Final train/val/test splits; tokenized, packed `uint32` blocks; mixed CPT datasets | Rebuildable from `interim/`; this is what gets uploaded to Kaggle |

Every output folder gets a `manifest.json` with its inputs, settings, seed, document and token counts, and SHA-256 checksums.

Current `raw/` contents:

```text
raw/a1_corpus/      train.txt, val.txt, test.txt: the Assignment 1 Urdu corpus (EOT-separated)
raw/cc100_ur/       ur.txt: the full CC-100 Urdu release (documents separated by blank lines)
raw/fineweb2_urd/   fineweb2_urd.jsonl + manifest.json: FineWeb-2 Urdu subset
raw/fineweb_edu/    fineweb_edu.jsonl + manifest.json: FineWeb-Edu English subset
```
