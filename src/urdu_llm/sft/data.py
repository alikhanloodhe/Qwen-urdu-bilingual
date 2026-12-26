"""SFT examples: language checks, ChatML encoding with assistant-only labels, and batching.

An example is one JSON line written by scripts/data/build_sft_mix.py:
  {"id": "...", "source": "dolly", "lang": "en", "task": "open_qa",
   "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
The system prompt is not stored; it is added at encoding time from the config, so it can be changed
without rebuilding the data.
"""
import json
import re
import unicodedata

import torch

from urdu_llm.data.normalize import normalize

ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# Letters used in Pashto (and Sindhi) but never in Urdu: rows with these are not Urdu.
PASHTO_LETTERS = re.compile(r"[ښږځڅګډټړۍې]")
CODE_HINT = re.compile(r"```|\bdef |\bimport |\breturn |</?[a-z]+>|[{};]\s*\n")

IGNORE_INDEX = -100


def script_lang(text: str) -> str | None:
    """'ur' if most letters are Arabic-script, 'en' if most are Latin, None if neither dominates."""
    ar, la = len(ARABIC_LETTER.findall(text)), len(LATIN_LETTER.findall(text))
    if ar + la == 0:
        return None
    if ar / (ar + la) >= 0.6:
        return "ur"
    if la / (ar + la) >= 0.6:
        return "en"
    return None


def clean_text(text: str, lang: str) -> str:
    """Urdu: the project-wide normaliser (letters, digits, invisible marks). English: NFC + trim only,
    so code indentation survives."""
    if lang == "ur":
        return normalize(text)
    return unicodedata.normalize("NFC", text).strip()


def make_example(source: str, idx, user: str, assistant: str, lang: str, task: str) -> dict:
    return {"id": f"{source}-{idx}", "source": source, "lang": lang, "task": task,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def read_examples(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def val_groups(rows: list[dict]) -> dict:
    """The held-out SFT sets: single-turn Urdu, single-turn English, and all multi-turn conversations
    (incl. language switches). Shared by SFT training and evaluation so both report the same sets."""
    groups = {"val_ur": [r for r in rows if len(r["messages"]) == 2 and r["lang"] == "ur"],
              "val_en": [r for r in rows if len(r["messages"]) == 2 and r["lang"] == "en"],
              "val_multiturn": [r for r in rows if len(r["messages"]) > 2]}
    return {k: v for k, v in groups.items() if v}


# --- encoding -------------------------------------------------------------------------------

def encode_chat(tokenizer, messages: list[dict], system_prompt: str | None) -> dict:
    """ChatML token ids with labels on the assistant replies only.

    Each assistant turn is supervised on its content plus the closing <|im_end|>, so the model learns
    when to stop; the system/user turns and the "<|im_start|>assistant\\n" header are masked.
    The prefix property of the template is checked, so a template change cannot silently shift labels.
    """
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(messages)
    ids: list[int] = []
    labels: list[int] = []
    target_bytes = 0
    done = ""                      # template text already turned into ids
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        # The prompt is tokenised on its own, exactly as at inference time.
        prompt = tokenizer.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(msgs[:i + 1], tokenize=False)
        if not prompt.startswith(done) or not full.startswith(prompt):
            raise ValueError("chat template is not prefix-consistent; cannot mask user turns")
        p_ids = tokenizer(prompt[len(done):], add_special_tokens=False)["input_ids"]
        reply = full[len(prompt):]
        # supervise up to and including <|im_end|>; the trailing newline belongs to the next turn
        end = reply.rfind("<|im_end|>") + len("<|im_end|>")
        r_ids = tokenizer(reply[:end], add_special_tokens=False)["input_ids"]
        tail = tokenizer(reply[end:], add_special_tokens=False)["input_ids"]
        ids += p_ids + r_ids + tail
        labels += [IGNORE_INDEX] * len(p_ids) + r_ids + [IGNORE_INDEX] * len(tail)
        target_bytes += len(m["content"].encode("utf-8"))
        done = full
    return {"input_ids": ids, "labels": labels, "target_bytes": target_bytes,
            "target_tokens": sum(l != IGNORE_INDEX for l in labels)}


class SFTDataset(torch.utils.data.Dataset):
    """Pre-tokenised examples; anything longer than max_len is dropped (and counted), never cut,
    so the model never learns from a reply with its ending removed."""

    def __init__(self, examples: list[dict], tokenizer, system_prompt: str | None, max_len: int):
        self.items, self.dropped = [], 0
        for ex in examples:
            enc = encode_chat(tokenizer, ex["messages"], system_prompt)
            if len(enc["input_ids"]) > max_len:
                self.dropped += 1
                continue
            self.items.append(enc)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return {"input_ids": it["input_ids"], "labels": it["labels"]}

    def lengths(self) -> list[int]:
        return [len(it["input_ids"]) for it in self.items]

    def totals(self) -> dict:
        return {"examples": len(self.items), "dropped_too_long": self.dropped,
                "tokens": sum(len(it["input_ids"]) for it in self.items),
                "target_tokens": sum(it["target_tokens"] for it in self.items),
                "target_bytes": sum(it["target_bytes"] for it in self.items)}


class PadCollator:
    """Right-pads a batch to its longest example (labels padded with -100)."""

    def __init__(self, pad_id: int, multiple_of: int = 8):
        self.pad_id, self.multiple_of = pad_id, multiple_of

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        n = -(-n // self.multiple_of) * self.multiple_of
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
