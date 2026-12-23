# data/

This folder is not in git: it is large and holds mixed-rights text that must stay inside the course. Sources, licences and checksums are documented in [../docs/DATA_SOURCES.md](../docs/DATA_SOURCES.md).

There are three stages. Each one reads the previous stage and writes new files, so there is always exactly one raw copy and one clean copy.

| Folder | Contents | Rule |
|---|---|---|
| `raw/` | Data exactly as downloaded or collected | **Read-only.** Never edit; re-download with `scripts/data/download_hf_subset.py` |
| `interim/` | Per-source cleaned text: normalized, boilerplate removed, language-filtered, deduplicated, decontaminated | Rebuildable from `raw/` with the cleaning scripts |
| `processed/` | `pools/`: one tokenized `uint32` array per source and split; `mixes/`: block indices for each CPT mix | Rebuildable from `interim/`; this is what gets uploaded to Kaggle (as a **private** dataset) |

The pipeline is described in [../docs/DATA_PIPELINE.md](../docs/DATA_PIPELINE.md). Every output folder gets a `manifest.json` with its inputs, settings, seed, document and token counts, and SHA-256 checksums.

Current `raw/` contents:

```text
raw/a1_corpus/      train.txt, val.txt, test.txt: the Assignment 1 Urdu corpus (EOT-separated)
raw/cc100_ur/       ur.txt: the full CC-100 Urdu release (documents separated by blank lines)
raw/fineweb2_urd/   fineweb2_urd.jsonl + manifest.json: FineWeb-2 Urdu subset
raw/fineweb_edu/    fineweb_edu.jsonl + manifest.json: FineWeb-Edu English subset
```

Built contents:

```text
interim/urdu/       train.jsonl (199,074 docs), val.jsonl (A1 val + 1% FineWeb-2), test.jsonl (A1 test)
interim/english/    train.jsonl (107,761 docs), val.jsonl (1,088 docs)
interim/audit/      cleaning_audit.json: removed boilerplate, near-duplicates, rejection samples
processed/pools/    ur_a1_{train,val,test}, ur_fw2_{train,val}, en_fwedu_{train,val} (.bin + .idx.npy), 1.4 GB
processed/mixes/    main_ur75, ablation_ur{50,75,90,100}: index.npy + manifest.json, 5.4 MB
```
