"""Document-level cleaning and quality filters for the CPT corpus.

Urdu cleaning has two kinds of steps:
- per-document fixes that need no corpus context (`fix_urdu_document`)
- corpus-aware boilerplate removal, which needs line and title-suffix frequencies counted
  over the whole (deduplicated) corpus first (`strip_boilerplate`)
Thresholds were calibrated on samples of the A1 corpus and FineWeb-2 Urdu (2026-12-24).
"""
import re
import unicodedata
from collections import Counter

from urdu_llm.data.normalize import normalize

# --- Per-document fixes -------------------------------------------------------------------

# InPage-to-Unicode conversion errors seen in CC-100 / FineWeb-2: hamza rendered as "¿".
MOJIBAKE = {"و¿": "ؤ", "ہ¿": "ۂ"}
PRESENTATION_GLYPHS = re.compile("[\ufb50-\ufdff\ufe70-\ufefc]")


def fix_urdu_document(text: str, counts: Counter) -> str:
    """Repair encoding damage, normalize (A1 rules), drop lines with U+FFFD, strip lines."""
    for bad, good in MOJIBAKE.items():
        if bad in text:
            counts["mojibake_fixed"] += text.count(bad)
            text = text.replace(bad, good)

    def expand(m):  # expand Arabic presentation glyphs only; never NFKC the whole document
        counts["presentation_glyphs_expanded"] += 1
        return unicodedata.normalize("NFKC", m[0])

    text = normalize(PRESENTATION_GLYPHS.sub(expand, text))
    lines = []
    for line in text.split("\n"):
        if "\ufffd" in line:
            counts["lines_with_replacement_char"] += 1
            continue
        lines.append(line.strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def fix_urdu_job(text: str):
    """Picklable wrapper for multiprocessing: returns (fixed_text, counts)."""
    counts = Counter()
    return fix_urdu_document(text, counts), dict(counts)


# --- Corpus-aware boilerplate removal -----------------------------------------------------

TITLE_SUFFIX = re.compile(r"^(.{10,}?)\s+[-–—|]\s+([^-–—|]{2,60})$")
BOILERPLATE_MIN_DOCS = 5          # a line of >= 4 words seen in this many documents is boilerplate
BOILERPLATE_MIN_DOCS_SHORT = 200  # any line (e.g. "شیئر کریں") seen in this many documents
TITLE_SUFFIX_MIN_DOCS = 20        # a title suffix seen this often is a site name


def line_key(line: str) -> str:
    return line.strip()


def count_corpus_stats(texts):
    """Document frequency of each line, and frequency of title suffixes on first lines."""
    line_df, suffix_df = Counter(), Counter()
    for text in texts:
        lines = [l for l in text.split("\n") if l.strip()]
        line_df.update({line_key(l) for l in lines})
        if lines and (m := TITLE_SUFFIX.match(lines[0])):
            suffix_df[m.group(2).strip()] += 1
    return line_df, suffix_df


def is_boilerplate(line: str, line_df: Counter) -> bool:
    df = line_df.get(line_key(line), 0)
    return (df >= BOILERPLATE_MIN_DOCS and len(line.split()) >= 4) or df >= BOILERPLATE_MIN_DOCS_SHORT


HEADING_MAX_WORDS = 6
SENTENCE_END = ("۔", ".", "؟", "?", "!", ":", "،", ",")


def is_heading_like(line: str) -> bool:
    """Short line without sentence punctuation: a section heading or a menu item."""
    s = line.strip()
    return len(s.split()) <= HEADING_MAX_WORDS and not s.endswith(SENTENCE_END)


def strip_boilerplate(text: str, line_df: Counter, suffix_df: Counter, counts: Counter) -> str:
    """Remove corpus-frequent lines.

    Frequent sentence-like lines (disclaimers, cookie notices) are always removed. Frequent
    heading-like lines are removed only at the top/bottom of a page or next to another frequent
    line: navigation menus come in runs, while Wikipedia section headings ("تاریخ", "ابتدائی زندگی")
    are isolated between paragraphs and are kept as document structure.
    """
    lines = text.split("\n")
    # Site-name suffix on the title line ("خبر کی سرخی - BBC News اردو"), then a duplicated title.
    first = next((i for i, l in enumerate(lines) if l.strip()), None)
    if first is not None and (m := TITLE_SUFFIX.match(lines[first])) \
            and suffix_df[m.group(2).strip()] >= TITLE_SUFFIX_MIN_DOCS:
        lines[first] = m.group(1).strip()
        counts["title_site_suffix_removed"] += 1
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    flagged = {i for i in nonempty if is_boilerplate(lines[i], line_df)}
    drop = set()
    for k, i in enumerate(nonempty):
        if i not in flagged:
            continue
        if not is_heading_like(lines[i]):
            drop.add(i)
            continue
        at_edge = k == 0 or k >= len(nonempty) - 2
        in_run = (k > 0 and nonempty[k - 1] in flagged) or \
                 (k + 1 < len(nonempty) and nonempty[k + 1] in flagged)
        if at_edge or in_run:
            drop.add(i)
        else:
            counts["frequent_heading_kept"] += 1
    counts["boilerplate_lines_removed"] += len(drop)
    kept = [l for i, l in enumerate(lines) if i not in drop]
    nonempty = [i for i, l in enumerate(kept) if l.strip()]
    if len(nonempty) >= 2 and kept[nonempty[0]].strip() == kept[nonempty[1]].strip():
        kept.pop(nonempty[0])
        counts["duplicated_title_removed"] += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


# --- Quality filters ----------------------------------------------------------------------

URDU_FUNCTION_WORDS = frozenset(
    "کے کی کا ہے میں اور سے کو نے پر یہ ہیں تھا تھی تھے ہو بھی کہ جو گیا ایک اس".split())
MIN_WORDS = 50
MIN_ARABIC_LETTER_RATIO = 0.65   # same as Assignment 1
MIN_URDU_FUNCTION_WORD_RATIO = 0.08  # 1st percentile of A1 ≈ 0.07 (lists/tables); FineWeb-2 1st pct ≈ 0.15
MAX_DUPLICATE_LINE_FRACTION = 0.30   # Gopher-style repetition filter
TEASER_MIN = 2                       # A1 rule: listing pages of "..."-ended teasers
TEASER_FRACTION = 0.40


def urdu_reject_reason(text: str):
    words = text.split()
    if len(words) < MIN_WORDS:
        return "under_50_words"
    letters = [c for c in text if c.isalpha()]
    arabic = sum("ARABIC" in unicodedata.name(c, "") for c in letters)
    if not letters or arabic / len(letters) < MIN_ARABIC_LETTER_RATIO:
        return "low_arabic_letter_ratio"
    if sum(w in URDU_FUNCTION_WORDS for w in words) / len(words) < MIN_URDU_FUNCTION_WORD_RATIO:
        return "low_urdu_function_word_ratio"  # lists/tables, or Persian/Arabic/Punjabi text
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 5 and 1 - len(set(lines)) / len(lines) > MAX_DUPLICATE_LINE_FRACTION:
        return "repeated_lines"
    teasers = sum(l.endswith(("...", "…")) and len(l.split()) < 100 for l in lines)
    if teasers >= TEASER_MIN and teasers / len(lines) >= TEASER_FRACTION:
        return "teaser_collection"
    return None


def clean_english(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def english_reject_reason(text: str):
    if len(text.split()) < MIN_WORDS:
        return "under_50_words"
    if "\ufffd" in text:
        return "replacement_char"
    return None
