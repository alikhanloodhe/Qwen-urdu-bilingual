"""Tests for the data pipeline. Run: python -m pytest tests/"""
import json
from collections import Counter

import numpy as np
import pytest

from urdu_llm.data import clean, dedup, mix
from urdu_llm.data.normalize import normalize

URDU_SENTENCE = ("پاکستان کا دارالحکومت اسلام آباد ہے اور یہ شہر اپنی خوبصورتی کے لیے مشہور ہے۔ "
                 "یہاں بہت سے لوگ کام کرنے کے لیے آتے ہیں اور اس کی آبادی تیزی سے بڑھ رہی ہے۔ ")


def test_normalize_arabic_letters_and_digits():
    assert normalize("كتاب  ي ١٢٣ ہے") == "کتاب ی 123 ہے"


def test_mojibake_fix():
    counts = Counter()
    out = clean.fix_urdu_document("سو¿ال", counts)
    assert "¿" not in out and "ؤ" in out
    assert counts["mojibake_fixed"] == 1


def test_replacement_char_lines_dropped():
    counts = Counter()
    out = clean.fix_urdu_document("اچھی لائن\nخراب \ufffd لائن", counts)
    assert out == "اچھی لائن"


def test_urdu_filters():
    good = URDU_SENTENCE * 3
    assert clean.urdu_reject_reason(good) is None
    assert clean.urdu_reject_reason("مختصر متن") == "under_50_words"
    assert clean.urdu_reject_reason("This is English text only. " * 20) == "low_arabic_letter_ratio"
    assert clean.urdu_reject_reason("\n".join(["ایک ہی لائن بار بار دہرائی گئی ہے اور یہ ہے"] * 10)
                                    + "\n" + good) == "repeated_lines"


def test_boilerplate_removed_only_when_frequent():
    nav = "اس پوسٹ کو شیئر کریں فیس بک"
    docs = [f"عنوان نمبر {i}\n{URDU_SENTENCE}{i}\n{nav}" for i in range(clean.BOILERPLATE_MIN_DOCS)]
    line_df, suffix_df = clean.count_corpus_stats(docs)
    out = clean.strip_boilerplate(docs[0], line_df, suffix_df, Counter())
    assert nav not in out and "عنوان نمبر 0" in out
    line_df, suffix_df = clean.count_corpus_stats(docs[:2])  # too rare to count as boilerplate
    assert nav in clean.strip_boilerplate(docs[0], line_df, suffix_df, Counter())


def test_frequent_section_heading_kept_but_menu_run_removed():
    menu = ["مرکزی مواد پر جائیں", "تلاش پر جائیں"]
    docs = [f"عنوان {i}\n" + "\n".join(menu) + f"\n{URDU_SENTENCE}{i}\nتاریخ\n{URDU_SENTENCE}ب{i}\n{URDU_SENTENCE}ج{i}"
            for i in range(clean.BOILERPLATE_MIN_DOCS_SHORT)]
    line_df, suffix_df = clean.count_corpus_stats(docs)
    out = clean.strip_boilerplate(docs[0], line_df, suffix_df, Counter())
    assert "\nتاریخ\n" in out
    assert not any(m in out for m in menu)


def test_minhash_finds_near_duplicates_only():
    base = (URDU_SENTENCE * 8).split()
    near = base.copy()
    near[10] = "تبدیل"          # one word changed
    other = ("Completely different English text about climate science and oceans. " * 12).split()
    sigs = np.stack([dedup.signature(" ".join(t)) for t in (base, near, other)])
    ids = dedup.cluster(sigs)
    assert ids[0] == ids[1] and ids[0] != ids[2]


@pytest.fixture
def pools_dir(tmp_path):
    rng = np.random.default_rng(0)
    sizes = {"ur_a1_train": 300_000, "ur_fw2_train": 100_000, "en_fwedu_train": 200_000}
    for i, (name, n) in enumerate(sizes.items()):
        # each pool's tokens encode its identity so mixes can be checked: value // 1000 == pool number
        (rng.integers(0, 1000, n) + 1000 * i).astype(np.uint32).tofile(tmp_path / f"{name}.bin")
    manifest = {"created": "test", "pools": {k: {"tokens": v} for k, v in sizes.items()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def mix_cfg(name, ur, total=200_000):
    return {"name": name, "seed": 417, "seq_len": 100, "total_tokens": total,
            "languages": {"urdu": {"ratio": ur, "pools": {"ur_a1_train": None, "ur_fw2_train": None}},
                          "english": {"ratio": round(1 - ur, 2), "pools": {"en_fwedu_train": None}}}}


def test_mix_ratio_and_reader(pools_dir, tmp_path):
    m = mix.build_mix(mix_cfg("m75", 0.75), str(pools_dir), str(tmp_path / "m75"))
    assert m["tokens"] == 200_000
    assert m["language_share"] == {"urdu": 0.75, "english": 0.25}
    assert m["tokens_per_pool"]["ur_a1_train"] == 3 * m["tokens_per_pool"]["ur_fw2_train"]
    ds = mix.MixedBlockDataset(str(tmp_path / "m75"))
    assert len(ds) == 2000 and ds[0].shape == (100,) and ds[0].dtype == np.int64
    english = sum(int(ds[i][0]) // 1000 == 2 for i in range(len(ds)))
    assert english == 500
    assert len({tuple(r) for r in ds.index.tolist()}) == len(ds)  # sampled without replacement


def test_ablation_mixes_are_nested(pools_dir, tmp_path):
    blocks = {}
    for ur in (0.5, 0.75, 0.9):
        m = mix.build_mix(mix_cfg(f"m{ur}", ur), str(pools_dir), str(tmp_path / f"m{ur}"))
        idx = np.load(tmp_path / f"m{ur}" / "index.npy")
        blocks[ur] = {(m["pools"][p], b) for p, b in idx.tolist() if m["pools"][p].startswith("ur_")}
    assert blocks[0.5] < blocks[0.75] < blocks[0.9]


def test_mix_rejects_oversized_budget(pools_dir, tmp_path):
    with pytest.raises(ValueError):
        mix.build_mix(mix_cfg("big", 0.75, total=10_000_000), str(pools_dir), str(tmp_path / "big"))
