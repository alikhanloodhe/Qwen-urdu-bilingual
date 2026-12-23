# Copied unchanged (below this header) from our Assignment 1 release (final-cleanup-v3):
# docs/reference/assignment1/Urdu-BPE-Tokenizer/src/normalize.py
# Use this same function for CPT data, eval sets, SFT data and demo input.
"""
normalize.py - Custom Urdu Unicode Normalizer for CS 417 Assignment 1.

Performs deterministic, rule-based normalization on Urdu text:
1. Unicode NFC normalization.
2. Canonical character mapping:
   - Arabic Yeh (U+064A) & Alef Maksura (U+0649) -> Urdu Yeh (U+06CC)
   - Arabic Kaf (U+0643) -> Urdu Kaf (U+06A9)
   - Arabic Heh (U+0647) -> Urdu Gol Heh (U+06C1)
   - Preserves Do-chashmi Heh (U+06BE) as distinct from Gol Heh (U+06C1)
3. Tatweel (U+0640) removal.
4. Invisible control characters removal (BOM, ZWJ, direction marks),
   while PRESERVING intentional Zero-Width Non-Joiner (ZWNJ, U+200C).
5. Digit normalization: Arabic-Indic (U+0660-0669) and Eastern Arabic-Indic/Persian
   (U+06F0-06F9) mapped to standard ASCII 0-9.
6. Whitespace cleanup: Non-breaking spaces collapsed, runs of spaces reduced,
   stray line breaks collapsed, paragraph breaks (double newlines) preserved.
"""

import unicodedata
import re

# Explicit character replacement table
CHAR_MAP = {
    # Yeh variants -> Urdu Yeh (ی)
    '\u064A': '\u06CC',  # Arabic Yeh (ي)
    '\u0649': '\u06CC',  # Alef Maksura (ى)
    
    # Kaf variant -> Urdu Kaf (ک)
    '\u0643': '\u06A9',  # Arabic Kaf (ك)
    
    # Heh variants:
    # Arabic Heh (ه) -> Urdu Gol Heh (ہ).
    # Note: Do-chashmi Heh (ھ / U+06BE) is NOT mapped; it is preserved as an independent Urdu letter.
    '\u0647': '\u06C1',  # Arabic Heh (ه) -> Urdu Gol Heh (ہ)
    
    # Tatweel removal
    '\u0640': '',        # Kashida / Tatweel (ـ)
    
    # Arabic-Indic digits (U+0660 - U+0669) -> ASCII '0'-'9'
    '\u0660': '0', '\u0661': '1', '\u0662': '2', '\u0663': '3', '\u0664': '4',
    '\u0665': '5', '\u0666': '6', '\u0667': '7', '\u0668': '8', '\u0669': '9',
    
    # Eastern Arabic-Indic / Persian / Urdu digits (U+06F0 - U+06F9) -> ASCII '0'-'9'
    '\u06F0': '0', '\u06F1': '1', '\u06F2': '2', '\u06F3': '3', '\u06F4': '4',
    '\u06F5': '5', '\u06F6': '6', '\u06F7': '7', '\u06F8': '8', '\u06F9': '9',
}
TRANSLATION_TABLE = str.maketrans(CHAR_MAP)

# Invisible and directional characters to strip:
# U+FEFF: Byte Order Mark / Zero Width No-Break Space
# U+200D: Zero Width Joiner (ZWJ)
# U+200E: Left-to-Right Mark (LRM)
# U+200F: Right-to-Left Mark (RLM)
# U+202A - U+202E: Directional embedding / override controls
# U+2066 - U+2069: Directional isolate controls
# NOTE: U+200C (ZWNJ) is deliberately EXCLUDED from this pattern and preserved.
STRIP_CONTROLS_RE = re.compile(r'[\uFEFF\u200D\u200E\u200F\u202A-\u202E\u2066-\u2069]')

# Space-like characters (NBSP, thin space, etc.)
SPACE_LIKE_RE = re.compile(r'[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]')


def normalize(text: str) -> str:
    """Normalize raw Urdu text according to Assignment 1 specifications."""
    if not text:
        return ""

    # 1. Unicode NFC normalization (composes base characters and diacritics canonically)
    text = unicodedata.normalize('NFC', text)

    # 2. Character translation (Yeh, Kaf, Heh, Tatweel, Digits)
    # Using translation table
    text = text.translate(TRANSLATION_TABLE)

    # 3. Strip unwanted control and directional formatting marks (preserving ZWNJ)
    text = STRIP_CONTROLS_RE.sub('', text)

    # 4. Standardize horizontal whitespace
    text = SPACE_LIKE_RE.sub(' ', text)

    # 5. Whitespace collapsing:
    # - Collapse runs of tabs/spaces to single space per line
    # - Strip leading/trailing space from each line
    lines = [re.sub(r'[ \t\f\v]+', ' ', line).strip() for line in text.splitlines()]

    # - Collapse 3 or more consecutive newlines into 2 (paragraph break)
    text = '\n'.join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()

    return text


if __name__ == '__main__':
    sample = "یہ ایک نمونہ ہے: كتاﺏ، تاريخ، ١٢٣٤٥ اور ۱۲۳۴۵ـ۔"
    print("Original:", sample)
    print("Normalized:", normalize(sample))
