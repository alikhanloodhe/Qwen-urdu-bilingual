"""Download the SFT instruction datasets (pinned revisions) and build the bilingual SFT mix.

  python scripts/data/build_sft_mix.py --config configs/sft/data_mix.yaml --out data/sft

Writes data/sft/<name>/{train,val}.jsonl and manifest.json. The same command runs inside the Kaggle
notebook, so the mix never has to be uploaded; check that manifest.json's sha256 values match.
Why each dataset and each filter: docs/SFT_DATA.md.

Each reader yields candidates in a seeded random order:
  {"task": ..., "lang": "ur" | "en" | "mixed", "uid": optional id of the underlying item,
   "turns": [(role, text, text_language), ...]}
A uid is used at most once across all sources (e.g. one Alpaca item is either a single-turn Urdu
example, a two-turn language-switch example, or an English example, never two of these).
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
from collections import Counter

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from urdu_llm.data.io import sha256_file, write_jsonl  # noqa: E402
from urdu_llm.sft.data import CODE_HINT, PASHTO_LETTERS, clean_text, script_lang  # noqa: E402

XLSUM_PROMPTS = [
    "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\n{text}",
    "اس مضمون کا دو تین جملوں میں خلاصہ کریں۔\n\n{text}",
    "{text}\n\nاوپر دی گئی خبر کا خلاصہ بیان کریں۔",
    "مندرجہ ذیل متن کا خلاصہ پیش کریں:\n\n{text}",
]
HEADLINE_FOLLOWUPS = [                      # second turn of a summary conversation -> the article's headline
    "اس خبر کے لیے ایک مختصر سرخی لکھیں۔",
    "اب اسے مزید مختصر کر کے ایک سطر کی سرخی بنا دیں۔",
    "اس کا ایک جملے کا عنوان تجویز کریں۔",
    "Make it even shorter: give it a one-line headline in Urdu.",
]
TO_ENGLISH = ["یہی بات انگریزی میں بتائیں۔", "اس جواب کا انگریزی میں ترجمہ کر دیں۔", "اب یہی جواب انگریزی میں لکھیں۔",
              "Can you give me this answer in English?", "Please say the same thing in English."]
TO_URDU = ["Now say the same thing in Urdu.", "Please translate your answer into Urdu.",
           "Can you answer this in Urdu instead?", "یہی جواب اردو میں دیں۔", "اس کا اردو میں ترجمہ کریں۔"]
EN_WORDS = set("the and is are to of you it that this for with in be can what how your i".split())
NOT_EN_WORDS = set("der die und das ist nicht el la que los las por una les des est pas il che di "
                   "per non è é não não você de en".split())


def fetch(src: dict, filename: str | None = None) -> str:
    return hf_hub_download(src["repo"], filename or src["file"], repo_type="dataset", revision=src["revision"])


def join(instruction: str, extra: str | None) -> str:
    extra = (extra or "").strip()
    return f"{instruction.strip()}\n\n{extra}" if extra else instruction.strip()


def prompt_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def cand(task, lang, turns, uid=None):
    return {"task": task, "lang": lang, "turns": turns, "uid": uid}


def single(task, user, reply, lang, uid=None):
    return cand(task, lang, [("user", user, lang), ("assistant", reply, lang)], uid)


def skip(log, reason):
    log.setdefault("skipped", Counter())[reason] += 1


def looks_english(text: str) -> bool:
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    if not words or script_lang(text) != "en":
        return False
    en = sum(w in EN_WORDS for w in words) / len(words)
    other = sum(w in NOT_EN_WORDS for w in words) / len(words)
    return en >= 0.08 and other < 0.02


# --- readers --------------------------------------------------------------------------------

def read_urdu_instruct(src, rng, log):
    rows = pq.read_table(fetch(src)).to_pylist()
    rng.shuffle(rows)
    for r in rows:
        task, user, reply = r["category"], r["instruction"], r["output"]
        lu, lr = script_lang(user), script_lang(reply)
        if task != "translation" and (lu is None or lu != lr):
            skip(log, "language_mismatch")         # e.g. an Urdu question answered in English
            continue
        if lr is None:
            skip(log, "no_language")
            continue
        # translation prompts mix both scripts; Urdu normalisation is safe for the English part
        yield cand(task, lr, [("user", user, "ur" if task == "translation" else lu), ("assistant", reply, lr)])


def _alpaca_rows(src, rng, log):
    rows = pq.read_table(fetch(src)).to_pylist()
    rng.shuffle(rows)
    for r in rows:
        if CODE_HINT.search(r["output"] + r["input"]) or "```" in r["urdu_output"]:
            skip(log, "code")                     # code does not survive machine translation
            continue
        ur_user, ur_reply = join(r["urdu_instruction"], r["urdu_input"]), r["urdu_output"]
        if script_lang(ur_user) != "ur" or script_lang(ur_reply) != "ur":
            skip(log, "not_urdu")
            continue
        yield r, ur_user, ur_reply, "alpaca:" + prompt_key(r["instruction"])


def read_urdu_alpaca(src, rng, log):
    for r, ur_user, ur_reply, uid in _alpaca_rows(src, rng, log):
        yield single("alpaca", ur_user, ur_reply, "ur", uid)


def read_language_switch(src, rng, log):
    """Two turns from one parallel Alpaca item: answer in one language, then the same answer in the other
    language on request. The second reply is the real parallel text, not a generated one."""
    for r, ur_user, ur_reply, uid in _alpaca_rows(src, rng, log):
        en_user, en_reply = join(r["instruction"], r["input"]), r["output"]
        if script_lang(en_reply) != "en":
            skip(log, "english_side_not_english")
            continue
        if rng.random() < 0.5:
            turns = [("user", ur_user, "ur"), ("assistant", ur_reply, "ur"),
                     ("user", rng.choice(TO_ENGLISH), "ur"), ("assistant", en_reply, "en")]
            task = "switch_ur_to_en"
        else:
            turns = [("user", en_user, "en"), ("assistant", en_reply, "en"),
                     ("user", rng.choice(TO_URDU), "ur"), ("assistant", ur_reply, "ur")]
            task = "switch_en_to_ur"
        yield cand(task, "mixed", turns, uid)


def read_aya(src, rng, log):
    rows = [r for r in pq.read_table(fetch(src)).to_pylist() if r["language"] == "Urdu"]
    log["labelled_urdu"] = len(rows)
    rng.shuffle(rows)
    for r in rows:
        if PASHTO_LETTERS.search(r["inputs"] + r["targets"]):
            skip(log, "pashto")
            continue
        if script_lang(r["targets"]) != "ur" or script_lang(r["inputs"]) != "ur":
            skip(log, "not_urdu")
            continue
        yield single("aya", r["inputs"], r["targets"], "ur")


def _xlsum_rows(src, rng, log):
    with tarfile.open(fetch(src)) as tar:
        member = next(m for m in tar.getnames() if m.endswith(f"urdu_{src['split']}.jsonl"))
        rows = [json.loads(line) for line in io.TextIOWrapper(tar.extractfile(member), encoding="utf-8")]
    rng.shuffle(rows)
    for r in rows:
        if script_lang(r["summary"]) != "ur" or script_lang(r["title"]) != "ur" or not r["text"].strip():
            skip(log, "not_urdu_or_empty")
            continue
        yield r


def read_xlsum(src, rng, log):
    for r in _xlsum_rows(src, rng, log):
        prompt = rng.choice(XLSUM_PROMPTS).format(text=r["text"].strip())
        yield single("summarization", prompt, r["summary"], "ur", "xlsum:" + r["id"])


def read_xlsum_headline(src, rng, log):
    """Summary, then "make it shorter": the second reply is the article's real BBC headline."""
    for r in _xlsum_rows(src, rng, log):
        prompt = rng.choice(XLSUM_PROMPTS).format(text=r["text"].strip())
        turns = [("user", prompt, "ur"), ("assistant", r["summary"], "ur"),
                 ("user", rng.choice(HEADLINE_FOLLOWUPS), "ur"), ("assistant", r["title"], "ur")]
        yield cand("summary_then_headline", "ur", turns, "xlsum:" + r["id"])


def read_oasst(src, rng, log):
    """English multi-turn conversations (top-ranked replies at every turn), human-written."""
    with open(fetch(src), encoding="utf-8") as f:
        rows = [json.loads(line)["text"] for line in f]
    rng.shuffle(rows)
    pat = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", re.S)
    for text in rows:
        msgs = pat.findall(text)
        if sum(role == "user" for role, _ in msgs) < 2:
            skip(log, "single_turn")
            continue
        if msgs[-1][0] != "assistant" or any(a == b for (a, _), (b, _) in zip(msgs, msgs[1:])):
            skip(log, "malformed")
            continue
        if re.search(r"open ?assistant|laion", text, re.I):
            skip(log, "names_the_assistant")      # would teach our model to call itself Open Assistant
            continue
        if not all(looks_english(m) for _, m in msgs):
            skip(log, "not_english")
            continue
        yield cand("multi_turn_chat", "en", [(role, m, "en") for role, m in msgs])


def read_dolly(src, rng, log):
    with open(fetch(src), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rng.shuffle(rows)
    for r in rows:
        user, reply = join(r["instruction"], r["context"]), r["response"]
        if script_lang(user) == "en" and script_lang(reply) == "en":
            yield single(r["category"], user, reply, "en")
        else:
            skip(log, "not_english")


def read_alpaca(src, rng, log):
    with open(fetch(src), encoding="utf-8") as f:
        rows = json.load(f)
    rng.shuffle(rows)
    for r in rows:
        user, reply = join(r["instruction"], r["input"]), r["output"]
        if script_lang(reply) in ("en", None) and script_lang(user) == "en":
            yield single("alpaca", user, reply, "en", "alpaca:" + prompt_key(r["instruction"]))


READERS = {"urdu_instruct": read_urdu_instruct, "urdu_alpaca": read_urdu_alpaca, "aya_urdu": read_aya,
           "xlsum_urdu": read_xlsum, "dolly": read_dolly, "alpaca_cleaned": read_alpaca,
           "language_switch": read_language_switch, "xlsum_headline": read_xlsum_headline,
           "oasst_en": read_oasst}


# --- build ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft/data_mix.yaml")
    ap.add_argument("--out", default="data/sft")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["length_tokenizer"])
    sys_msg = {"role": "system", "content": cfg["system_prompt"]}
    one_turn = tok.apply_chat_template([sys_msg, {"role": "user", "content": ""},
                                        {"role": "assistant", "content": ""}], tokenize=False)
    overhead = len(tok(one_turn)["input_ids"]) + 2     # +2: tokens can merge differently at the joins
    per_extra_message = 6                               # "<|im_start|>role\n" + "<|im_end|>\n" + margin

    def fits(turns):
        n = overhead + per_extra_message * (len(turns) - 2)
        return n + sum(len(tok(text)["input_ids"]) for _, text in turns) <= cfg["max_tokens"]

    # Prompts held out for evaluation must never appear in training data.
    ui = cfg["sources"]["urdu_instruct"]
    eval_prompts = {prompt_key(r["instruction"]) for r in
                    pq.read_table(fetch(ui, "data/test-00000-of-00001.parquet")).to_pylist()}

    seen_prompts, used_uids = set(), set()
    report, train, val = {}, [], []
    for name, src in cfg["sources"].items():
        rng = random.Random(f"{cfg['seed']}-{name}")
        log = {"repo": src["repo"], "revision": src["revision"], "file": src["file"]}
        caps = src.get("category_caps")
        limit = None if src.get("n", "all") == "all" else int(src["n"])
        taken, per_task, drops = [], Counter(), Counter()
        for c in READERS[src.get("reader", name)](src, rng, log):
            if caps and per_task[c["task"]] >= caps.get(c["task"], 0):
                continue
            if c["uid"] and c["uid"] in used_uids:
                drops["item_already_used"] += 1
                continue
            turns = [(role, clean_text(text, lang)) for role, text, lang in c["turns"]]
            if any(not text for _, text in turns):
                drops["empty"] += 1
                continue
            key = prompt_key(turns[0][1])
            if key in eval_prompts:
                drops["in_eval_set"] += 1
                continue
            if key in seen_prompts:
                drops["duplicate_prompt"] += 1
                continue
            if not fits(turns):
                drops["too_long"] += 1
                continue
            seen_prompts.add(key)
            if c["uid"]:
                used_uids.add(c["uid"])
            per_task[c["task"]] += 1
            taken.append({"id": f"{name}-{len(taken)}", "source": name, "lang": c["lang"], "task": c["task"],
                          "messages": [{"role": r, "content": t} for r, t in turns]})
            if limit and len(taken) >= limit:
                break
            if caps and all(per_task[t] >= n for t, n in caps.items()):
                break
        n_val = min(cfg["val_max"], max(1, round(cfg["val_fraction"] * len(taken))))
        val += taken[:n_val]
        train += taken[n_val:]
        log["skipped"] = dict(log.get("skipped", {}))
        log.update({"kept": len(taken), "train": len(taken) - n_val, "val": n_val, "tasks": dict(per_task),
                    "langs": dict(Counter(e["lang"] for e in taken)), "dropped": dict(drops)})
        report[name] = log
        print(f"{name:16s} kept {len(taken):6,}  (val {n_val})  tasks {dict(per_task)}  dropped {dict(drops)}",
              flush=True)

    random.Random(cfg["seed"]).shuffle(train)
    paths = {s: os.path.join(out_dir, f"{s}.jsonl") for s in ("train", "val")}
    write_jsonl(paths["train"], train)
    write_jsonl(paths["val"], val)

    def stats(rows):
        texts = [tok.apply_chat_template([sys_msg] + r["messages"], tokenize=False) for r in rows]
        n_tok = [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]
        return {"examples": len(rows), "langs": dict(Counter(r["lang"] for r in rows)),
                "sources": dict(Counter(r["source"] for r in rows)),
                "multi_turn": sum(len(r["messages"]) > 2 for r in rows),
                "qwen_tokens": sum(n_tok), "mean_qwen_tokens": round(sum(n_tok) / max(1, len(n_tok)), 1),
                "max_qwen_tokens": max(n_tok, default=0)}

    manifest = {"name": cfg["name"], "built": dt.datetime.now().isoformat(timespec="seconds"),
                "config": cfg, "sources": report,
                "train": stats(train), "val": stats(val),
                "sha256": {s: sha256_file(p) for s, p in paths.items()},
                "config_sha256": hashlib.sha256(open(args.config, "rb").read()).hexdigest()}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: manifest[k] for k in ("train", "val", "sha256")}, indent=1))


if __name__ == "__main__":
    main()
