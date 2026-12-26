"""Pick the LLM judge: score hand-written good and deliberately bad replies with every candidate judge.

  python scripts/eval/calibrate_judges.py                       # all candidates in configs/eval/judge.yaml
  python scripts/eval/calibrate_judges.py --judges google/gemma-4-31b-it:free --items 2   # quick check

For every calibration prompt the judge sees 5 replies (good, wrong_fact, wrong_language, unhelpful,
garbled) in a shuffled order, and again in the reversed order. Per judge it reports:
  pairwise   share of (prompt, order, bad reply) where the good reply scored higher (tie = 0.5)
  top1       share of (prompt, order) where the good reply scored strictly highest
  capped     share of wrong-language / garbled / unhelpful replies scored <= 3, as the rubric demands
  order_gap  mean |score change| of the same reply between the two orders (position bias; lower is better)
  valid      share of requests that returned usable JSON
Raw responses are cached in <output_dir>/responses.jsonl; rerunning only redoes failed or missing calls.
"""
import argparse
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from urdu_llm.eval.judge import Cache, make_judges

BAD = ["wrong_fact", "wrong_language", "unhelpful", "garbled"]
CAPPED = ["wrong_language", "unhelpful", "garbled"]


def garble(text: str, seed: str) -> str:
    words = text.split()
    rng = random.Random(seed)
    for _ in range(10):
        rng.shuffle(words)
        if " ".join(words) != text:
            break
    return " ".join(words)


def build_items(path: str, seed: int) -> list[dict]:
    items = yaml.safe_load(open(path, encoding="utf-8"))["items"]
    for it in items:
        it["replies"] = {"good": it["good"], **{k: it[k] for k in BAD if k != "garbled"},
                         "garbled": garble(it["good"], f"{seed}-{it['id']}")}
        order = list(it["replies"])
        random.Random(f"{seed}-order-{it['id']}").shuffle(order)
        it["orders"] = [order, order[::-1]]
    return items


def summarise(judge: str, items: list[dict], cache: Cache, n_orders: int) -> dict:
    pair, top1, capped, gaps, secs, valid, total = [], [], [], [], [], 0, 0
    per_bad = {b: [] for b in BAD}
    per_lang = {"ur": [], "en": []}
    for it in items:
        seen = {}
        for o in range(n_orders):
            total += 1
            r = cache.get(f"{judge}|{it['id']}|{o}")
            if not r:
                continue
            valid += 1
            secs.append(r.get("seconds", 0))
            s = dict(zip(it["orders"][o], r["scores"]))
            for k, v in s.items():
                seen.setdefault(k, []).append(v)
            top1.append(float(all(s["good"] > s[b] for b in BAD)))
            for b in BAD:
                p = 1.0 if s["good"] > s[b] else 0.5 if s["good"] == s[b] else 0.0
                pair.append(p)
                per_bad[b].append(p)
                per_lang[it["lang"]].append(p)
            capped += [float(s[b] <= 3) for b in CAPPED]
        gaps += [abs(v[0] - v[1]) for v in seen.values() if len(v) == 2]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {"judge": judge, "valid": round(valid / total, 3) if total else None, "pairwise": mean(pair),
            "top1": mean(top1), "capped": mean(capped), "order_gap": mean(gaps),
            "pairwise_by_bad": {b: mean(v) for b, v in per_bad.items()},
            "pairwise_by_lang": {k: mean(v) for k, v in per_lang.items()},
            "median_seconds": round(statistics.median(secs), 1) if secs else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/judge.yaml")
    ap.add_argument("--judges", nargs="*", help="default: the config's candidates")
    ap.add_argument("--items", type=int, help="only the first N calibration prompts")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cal = cfg["calibration"]
    judges = args.judges or cfg["candidates"]
    items = build_items(cal["items"], cal["shuffle_seed"])[:args.items]
    os.makedirs(cal["output_dir"], exist_ok=True)
    cache = Cache(os.path.join(cal["output_dir"], "responses.jsonl"))
    clients = make_judges(judges, cfg)

    tasks = [(j, it, o) for o in range(cal["orders"]) for it in items for j in judges
             if not cache.get(f"{j}|{it['id']}|{o}")]
    print(f"{len(judges)} judges x {len(items)} prompts x {cal['orders']} orders: {len(tasks)} requests to make",
          flush=True)

    def run(task):
        j, it, o = task
        replies = [it["replies"][k] for k in it["orders"][o]]
        r = clients[j].score(it["messages"], replies)
        cache.put(f"{j}|{it['id']}|{o}", {"judge": j, "item": it["id"], "order": it["orders"][o], **r})
        status = "ok" if r.get("scores") else ("ERROR " + str(r.get("error"))[:120] if r.get("error")
                                               else "unparsable: " + repr(r.get("content", ""))[:120])
        print(f"[{time.strftime('%H:%M:%S')}] {j} | {it['id']} | order {o}: {status} ({r.get('seconds', '-')} s)",
              flush=True)

    with ThreadPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(run, tasks))

    rows = sorted((summarise(j, items, cache, cal["orders"]) for j in judges),
                  key=lambda r: (-(r["pairwise"] or 0), r["order_gap"] if r["order_gap"] is not None else 99))
    lines = ["| judge | pairwise | top1 | capped | order_gap | valid | wrong_fact | wrong_lang | unhelpful | garbled "
             "| Urdu | English | median s |", "|---|" + "---|" * 12]
    for r in rows:
        b, l = r["pairwise_by_bad"], r["pairwise_by_lang"]
        lines.append(f"| {r['judge']} | {r['pairwise']} | {r['top1']} | {r['capped']} | {r['order_gap']} | {r['valid']} "
                     f"| {b['wrong_fact']} | {b['wrong_language']} | {b['unhelpful']} | {b['garbled']} "
                     f"| {l['ur']} | {l['en']} | {r['median_seconds']} |")
    report = "\n".join(lines)
    print("\n" + report)
    json.dump({"date": time.strftime("%Y-%m-%d"), "items": len(items), "orders": cal["orders"], "results": rows},
              open(os.path.join(cal["output_dir"], "results.json"), "w"), indent=1)
    open(os.path.join(cal["output_dir"], "report.md"), "w").write(report + "\n")


if __name__ == "__main__":
    main()
