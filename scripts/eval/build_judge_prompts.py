"""Build the held-out bilingual prompt set for the LLM-as-a-Judge comparison.

  python scripts/eval/build_judge_prompts.py                     # -> data/eval/judge_prompts.jsonl
  python scripts/eval/build_judge_prompts.py --sft-dir <dir>     # where the SFT mix lives (Kaggle)

Prompts come only from splits the SFT mix never trained on (pinned revisions, see configs/eval/judge.yaml):
  urdu-instruct test split      Urdu QA, Urdu->English and English->Urdu translation, Urdu language switch
  XL-Sum Urdu test split        Urdu news summarisation (short articles, so every model sees the whole text)
  Dolly rows not in the SFT mix English open QA, English summarisation, English language switch
The SFT mix's train/val files are read to prove no English prompt was trained on. The dataset text is
not committed to the public repo; the builder is deterministic, so it is rebuilt wherever it is needed
and checked by the hash written next to it.
Each line: {"id", "task", "lang" (of the prompt), "expect_lang" (of a correct reply), "messages",
            "reference" (the dataset's answer, for the report only; the judge does not see it), "source"}.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import tarfile

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from urdu_llm.sft.data import CODE_HINT, clean_text, script_lang

ARABIC = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[A-Za-z]")
XLSUM_PROMPTS = [                     # the SFT mix's own wording: the task format is not what is tested
    "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\n{text}",
    "اس مضمون کا دو تین جملوں میں خلاصہ کریں۔\n\n{text}",
    "{text}\n\nاوپر دی گئی خبر کا خلاصہ بیان کریں۔",
    "مندرجہ ذیل متن کا خلاصہ پیش کریں:\n\n{text}",
]
# Language-switch requests worded differently from the SFT mix's, to test generalisation.
SWITCH_TO_EN = ["براہ کرم یہی جواب دوبارہ انگریزی میں لکھیں۔", "Could you repeat that answer in English, please?",
                "اپنا جواب انگریزی زبان میں دہرائیں۔", "Now write the same answer in English."]
SWITCH_TO_UR = ["Please give me that answer again, but in Urdu.", "اب یہی بات اردو میں سمجھائیں۔",
                "Write your previous answer in Urdu, please.", "اپنے جواب کو اردو میں دوبارہ لکھیں۔"]


def key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def fetch(src: dict, filename: str | None = None) -> str:
    return hf_hub_download(src["repo"], filename or src["file"], repo_type="dataset", revision=src["revision"])


def user(text): return {"role": "user", "content": text}
def assistant(text): return {"role": "assistant", "content": text}


def row(rid, task, lang, expect, messages, reference, source):
    return {"id": rid, "task": task, "lang": lang, "expect_lang": expect, "messages": messages,
            "reference": reference, "source": source}


def urdu_instruct(src, n, rng):
    rows = pq.read_table(fetch(src)).to_pylist()
    rng.shuffle(rows)
    qa = [r for r in rows if r["category"] == "qa" and script_lang(r["instruction"]) == "ur"
          and script_lang(r["output"]) == "ur" and len(r["output"].split()) >= 4]
    tr = [r for r in rows if r["category"] == "translation"]
    # direction from the reply: an English reply to a prompt quoting Urdu text is Urdu -> English
    ur2en = [r for r in tr if script_lang(r["output"]) == "en" and ARABIC.search(r["instruction"])]
    en2ur = [r for r in tr if script_lang(r["output"]) == "ur" and LATIN.search(r["instruction"])]
    out = []
    for i, r in enumerate(qa[:n["ur_qa"]]):
        out.append(row(f"ur_qa-{i}", "qa", "ur", "ur", [user(clean_text(r["instruction"], "ur"))],
                       clean_text(r["output"], "ur"), "urdu-instruct:test"))
    for i, r in enumerate(ur2en[:n["ur_to_en"]]):
        out.append(row(f"ur_to_en-{i}", "translation", "ur", "en", [user(clean_text(r["instruction"], "ur"))],
                       r["output"].strip(), "urdu-instruct:test"))
    for i, r in enumerate(en2ur[:n["en_to_ur"]]):
        # prompts mix both scripts; the Urdu normaliser leaves Latin letters alone
        out.append(row(f"en_to_ur-{i}", "translation", "en", "ur", [user(clean_text(r["instruction"], "ur"))],
                       clean_text(r["output"], "ur"), "urdu-instruct:test"))
    rest = qa[n["ur_qa"]:]
    for i, r in enumerate(rest[:n["switch_to_en"]]):
        msgs = [user(clean_text(r["instruction"], "ur")), assistant(clean_text(r["output"], "ur")),
                user(SWITCH_TO_EN[i % len(SWITCH_TO_EN)])]
        out.append(row(f"switch_to_en-{i}", "language_switch", "ur", "en", msgs, None, "urdu-instruct:test"))
    return out


def xlsum(src, n, max_words, rng):
    with tarfile.open(fetch(src)) as tar:
        member = next(m for m in tar.getnames() if m.endswith("urdu_test.jsonl"))
        rows = [json.loads(line) for line in io.TextIOWrapper(tar.extractfile(member), encoding="utf-8")]
    rows = [r for r in rows if 80 <= len(r["text"].split()) <= max_words and script_lang(r["summary"]) == "ur"]
    rng.shuffle(rows)
    return [row(f"ur_summarization-{i}", "summarization", "ur", "ur",
                [user(XLSUM_PROMPTS[i % len(XLSUM_PROMPTS)].format(text=clean_text(r["text"], "ur")))],
                clean_text(r["summary"], "ur"), f"xlsum:test:{r['id']}") for i, r in enumerate(rows[:n])]


def dolly(src, n, max_words, trained, rng):
    rows = [json.loads(line) for line in open(fetch(src), encoding="utf-8")]
    rng.shuffle(rows)

    def ok(r):
        text = r["instruction"] + r["context"] + r["response"]
        prompt = f"{r['instruction'].strip()}\n\n{r['context'].strip()}" if r["context"].strip() else r["instruction"].strip()
        return (key(prompt) not in trained and script_lang(text) == "en" and not CODE_HINT.search(text)
                and not re.search(r"https?://", text) and len(r["context"].split()) <= max_words), prompt

    qa, summ = [], []
    for r in rows:
        good, prompt = ok(r)
        if not good:
            continue
        if r["category"] == "open_qa" and 3 <= len(r["response"].split()) <= 120:
            qa.append((prompt, r["response"].strip()))
        elif r["category"] == "summarization" and len(r["context"].split()) >= 60:
            summ.append((prompt, r["response"].strip()))
    out = [row(f"en_qa-{i}", "qa", "en", "en", [user(p)], ref, "dolly") for i, (p, ref) in enumerate(qa[:n["en_qa"]])]
    out += [row(f"en_summarization-{i}", "summarization", "en", "en", [user(p)], ref, "dolly")
            for i, (p, ref) in enumerate(summ[:n["en_summarization"]])]
    rest = qa[n["en_qa"]:]
    for i, (p, ref) in enumerate(rest[:n["switch_to_ur"]]):
        msgs = [user(p), assistant(ref), user(SWITCH_TO_UR[i % len(SWITCH_TO_UR)])]
        out.append(row(f"switch_to_ur-{i}", "language_switch", "en", "ur", msgs, None, "dolly"))
    return out


def prompt_hash(rows: list[dict]) -> str:
    blob = json.dumps([[r["id"], r["messages"]] for r in rows], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/judge.yaml")
    ap.add_argument("--sft-dir", default="data/sft/sft_mix_v2", help="the SFT mix (train.jsonl, val.jsonl)")
    ap.add_argument("--out", help="default: the config's prompts.path")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))["prompts"]
    src = cfg["sources"]
    out = args.out or cfg["path"]

    trained = set()
    for name in ("train.jsonl", "val.jsonl"):
        for line in open(os.path.join(args.sft_dir, name), encoding="utf-8"):
            for m in json.loads(line)["messages"]:
                if m["role"] == "user":
                    trained.add(key(m["content"]))

    n = cfg["counts"]
    rows = urdu_instruct(src["urdu_instruct"], n, random.Random(f"{cfg['seed']}-ui"))
    rows += xlsum(src["xlsum"], n["ur_summarization"], cfg["max_article_words"], random.Random(f"{cfg['seed']}-xl"))
    rows += dolly(src["dolly"], n, cfg["max_article_words"], trained, random.Random(f"{cfg['seed']}-dolly"))
    leaked = [r["id"] for r in rows if key(r["messages"][0]["content"]) in trained]
    if leaked:
        raise SystemExit(f"prompts found in the SFT data: {leaked}")
    for task, want in n.items():
        got = sum(r["id"].startswith(task + "-") for r in rows)
        if got != want:
            raise SystemExit(f"{task}: only {got} of {want} prompts available")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = prompt_hash(rows)
    with open(out + ".sha", "w") as f:
        f.write(h + "\n")
    by = {}
    for r in rows:
        by[r["id"].rsplit("-", 1)[0]] = by.get(r["id"].rsplit("-", 1)[0], 0) + 1
    print(f"{len(rows)} prompts -> {out} (hash {h}): " + ", ".join(f"{k} {v}" for k, v in by.items()))


if __name__ == "__main__":
    main()
