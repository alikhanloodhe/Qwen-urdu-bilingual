"""LLM-as-a-Judge comparison: both judges score every model's reply to every held-out prompt.

  python scripts/eval/run_judge.py                    # judge (cached) and write the report
  python scripts/eval/run_judge.py --report-only      # no requests: report from what is cached
  python scripts/eval/run_judge.py --judges prime-intellect/intellect-4:free

For each prompt the replies of all models are shown to the judge together (labelled A, B, ... in a
shuffled order, then again in the reversed order), with the rubric calibrated in calibrate_judges.py.
The judge never sees which model wrote a reply, nor the dataset's reference answer.
Results (outputs/eval/judge/): report.md, results.json, scores.jsonl (one line per judge, prompt, order,
model). Raw judge responses are cached in responses.jsonl, keyed by the exact replies shown, so a
rerun only sends what is missing; when a judge's daily request limit is reached the run says so and
the rest can be sent later (or with another key) by running it again.
"""
import argparse
import hashlib
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from urdu_llm.eval.judge import Cache, make_judges, split_judge
from urdu_llm.sft.data import script_lang


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(cfg: dict, gen_dir: str):
    path = cfg["prompts"]["path"]
    prompts = [json.loads(line) for line in open(path, encoding="utf-8")]
    want = open(path + ".sha").read().strip()
    replies = {}
    for name in cfg["generation"]["models"]:
        f = os.path.join(gen_dir, f"{name}.jsonl")
        if not os.path.exists(f + ".meta.json"):
            log(f"{name}: no replies in {gen_dir}, left out")
            continue
        meta = json.load(open(f + ".meta.json"))
        if meta.get("prompt_hash") != want:
            raise SystemExit(f"{name}: replies are for prompt set {meta.get('prompt_hash')}, not {want}")
        replies[name] = {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))}
    return prompts, replies


def orders_for(prompt_id: str, models: list[str], seed: int, n_orders: int) -> list[list[str]]:
    order = list(models)
    random.Random(f"{seed}-{prompt_id}").shuffle(order)
    return [order, order[::-1]][:n_orders]


def request_key(judge: str, prompt_id: str, o: int, shown: list[str]) -> str:
    digest = hashlib.sha256(json.dumps(shown, ensure_ascii=False).encode()).hexdigest()[:12]
    return f"{judge}|{prompt_id}|{o}|{digest}"


def bootstrap_ci(diffs: np.ndarray, n: int, seed: int = 417) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(n, len(diffs)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def ranks(xs) -> np.ndarray:
    """Ranks with ties given their average rank (as Spearman's correlation needs)."""
    xs = np.asarray(xs, dtype=float)
    order = np.argsort(xs, kind="stable")
    r = np.empty(len(xs))
    r[order] = np.arange(len(xs), dtype=float)
    for v in np.unique(xs):
        tie = xs == v
        r[tie] = r[tie].mean()
    return r


def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.std() == 0 or b.std() == 0:
        return None                     # undefined when one judge gives every reply the same score
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def analyse(scores: list[dict], prompts: list[dict], replies: dict, cfg: dict, judges: list[str]) -> dict:
    models = list(replies)
    meta = {p["id"]: p for p in prompts}
    mean = lambda xs: round(statistics.fmean(xs), 2) if xs else None
    # per (prompt, model): the mean over judges and orders
    cell = {}
    for s in scores:
        cell.setdefault((s["prompt"], s["model"]), []).append(s["score"])
    complete = [p["id"] for p in prompts if all((p["id"], m) in cell for m in models)]
    avg = {k: statistics.fmean(v) for k, v in cell.items()}

    def group_mean(model, keep):
        return mean([avg[(pid, model)] for pid in complete if keep(meta[pid])])

    groups = {"all": lambda p: True, "Urdu reply": lambda p: p["expect_lang"] == "ur",
              "English reply": lambda p: p["expect_lang"] == "en"}
    for task in sorted({p["task"] for p in prompts}):
        groups[task] = lambda p, t=task: p["task"] == t
    by_group = {g: {m: group_mean(m, keep) for m in models} for g, keep in groups.items()}
    per_judge = {j: {m: mean([s["score"] for s in scores if s["judge"] == j and s["model"] == m
                              and s["prompt"] in complete]) for m in models} for j in judges}

    pairs = []
    for a, b in cfg["comparison"]["pairs"]:
        if a not in models or b not in models:
            continue
        for g, keep in [("all", groups["all"]), ("Urdu reply", groups["Urdu reply"]),
                        ("English reply", groups["English reply"])]:
            ids = [pid for pid in complete if keep(meta[pid])]
            if not ids:
                continue
            d = np.array([avg[(pid, a)] - avg[(pid, b)] for pid in ids])
            ci = bootstrap_ci(d, cfg["comparison"]["bootstrap"])
            pairs.append({"a": a, "b": b, "group": g, "n": len(ids), "diff": round(float(d.mean()), 3), "ci95": ci,
                          "significant": ci[0] > 0 or ci[1] < 0,
                          "win": int((d > 0).sum()), "tie": int((d == 0).sum()), "loss": int((d < 0).sum())})

    # position bias: |score change| of the same reply between the two orders, per judge
    by_order = {}
    for s in scores:
        by_order.setdefault((s["judge"], s["prompt"], s["model"]), []).append(s["score"])
    order_gap = {j: mean([abs(v[0] - v[1]) for (jj, _, _), v in by_order.items() if jj == j and len(v) == 2])
                 for j in judges}

    # judge agreement: within a prompt, do the two judges rank each pair of models the same way?
    agree = {}
    if len(judges) >= 2:
        jm = {}
        for s in scores:
            jm.setdefault((s["judge"], s["prompt"], s["model"]), []).append(s["score"])
        j1, j2 = judges[:2]
        same = total = 0
        x, y = [], []
        for pid in complete:
            if not all((j, pid, m) in jm for j in (j1, j2) for m in models):
                continue
            s1 = {m: statistics.fmean(jm[(j1, pid, m)]) for m in models}
            s2 = {m: statistics.fmean(jm[(j2, pid, m)]) for m in models}
            x += list(s1.values())
            y += list(s2.values())
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    d1, d2 = np.sign(s1[a] - s1[b]), np.sign(s2[a] - s2[b])
                    if d1 != 0 and d2 != 0:
                        total += 1
                        same += d1 == d2
        if len(x) > 1:
            agree = {"judges": [j1, j2], "pairwise_agreement": round(same / total, 3) if total else None,
                     "pairs_compared": total, "spearman": correlation(ranks(x), ranks(y)),
                     "pearson": correlation(np.array(x), np.array(y))}

    # rule-based language consistency: the reply's script matches the language the prompt calls for
    lang = {}
    for m in models:
        ok = {"ur": [], "en": []}
        for p in prompts:
            r = replies[m].get(p["id"])
            if r is not None:
                ok[p["expect_lang"]].append(float(script_lang(r["reply"]) == p["expect_lang"]))
        lang[m] = {"all": mean(ok["ur"] + ok["en"]), "Urdu reply": mean(ok["ur"]), "English reply": mean(ok["en"]),
                   "switch": mean([float(script_lang(replies[m][p["id"]]["reply"]) == p["expect_lang"])
                                   for p in prompts if p["task"] == "language_switch" and p["id"] in replies[m]]),
                   "unfinished": mean([float(not r["finished"]) for r in replies[m].values()])}
    return {"models": models, "judges": judges, "prompts": len(prompts), "complete_prompts": len(complete),
            "mean_score": by_group, "mean_score_by_judge": per_judge, "pairs": pairs, "order_gap": order_gap,
            "judge_agreement": agree, "language_consistency": lang}


def report(res: dict) -> str:
    m = res["models"]
    head = "| | " + " | ".join(m) + " |\n|---|" + "---|" * len(m)
    out = [f"# LLM-as-a-Judge comparison\n\n{res['complete_prompts']} of {res['prompts']} prompts fully scored; "
           f"judges: {', '.join(res['judges'])}; each prompt scored in two reply orders. "
           "Scores are 1-10, the mean over judges and orders.\n", "## Mean judge score\n", head]
    for g, row in res["mean_score"].items():
        out.append(f"| {g} | " + " | ".join(str(row[x]) for x in m) + " |")
    out += ["\n## Mean score by judge\n", head]
    for j, row in res["mean_score_by_judge"].items():
        out.append(f"| {j} | " + " | ".join(str(row[x]) for x in m) + " |")
    out += ["\n## Paired comparisons\n", "Mean score difference A - B over prompts, 95% bootstrap interval; "
            "win/tie/loss counts prompts where A scored higher / equal / lower.\n",
            "| A vs B | group | n | diff | 95% CI | win/tie/loss |", "|---|---|---|---|---|---|"]
    for p in res["pairs"]:
        star = " *" if p["significant"] else ""
        out.append(f"| {p['a']} vs {p['b']} | {p['group']} | {p['n']} | {p['diff']:+.3f}{star} | "
                   f"[{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['win']}/{p['tie']}/{p['loss']} |")
    out.append("\n\\* the interval excludes 0.")
    out += ["\n## Language consistency (rule-based: the reply's script matches the expected language)\n",
            head.replace("| |", "| share |")]
    for k in ("all", "Urdu reply", "English reply", "switch", "unfinished"):
        label = "hit max_new_tokens" if k == "unfinished" else k
        out.append(f"| {label} | " + " | ".join(str(res["language_consistency"][x][k]) for x in m) + " |")
    out.append("\n## Judge reliability\n")
    for j, g in res["order_gap"].items():
        out.append(f"- {j}: mean |score change| between the two orders = {g}")
    a = res["judge_agreement"]
    if a:
        out.append(f"- agreement between judges: same ranking on {a['pairwise_agreement']} of {a['pairs_compared']} "
                   f"model pairs; Spearman {a['spearman']}, Pearson {a['pearson']} over (prompt, model) scores")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/judge.yaml")
    ap.add_argument("--generations", help="default: the config's generation.output_dir")
    ap.add_argument("--judges", nargs="*", help="default: the config's judges")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cmp_cfg = cfg["comparison"]
    judges = args.judges or cfg["judges"]
    prompts, replies = load(cfg, args.generations or cfg["generation"]["output_dir"])
    models = list(replies)
    os.makedirs(cmp_cfg["output_dir"], exist_ok=True)
    cache = Cache(os.path.join(cmp_cfg["output_dir"], "responses.jsonl"))

    tasks = []
    for p in prompts:
        if not all(p["id"] in replies[m] for m in models):
            continue
        for o, order in enumerate(orders_for(p["id"], models, cmp_cfg["shuffle_seed"], cmp_cfg["orders"])):
            shown = [replies[m][p["id"]]["reply"] for m in order]
            for j in judges:
                k = request_key(j, p["id"], o, shown)
                tasks.append((j, p, o, order, shown, k))
    todo = [t for t in tasks if not cache.get(t[5])]
    log(f"{len(models)} models x {len(prompts)} prompts x {cmp_cfg['orders']} orders x {len(judges)} judges: "
        f"{len(tasks)} requests, {len(todo)} not cached")

    stopped = {}
    if todo and not args.report_only:
        clients = make_judges(judges, cfg)

        def run(t):
            j, p, o, order, shown, k = t
            if j in stopped:
                return
            r = clients[j].score(p["messages"], shown)
            if r.get("daily_limit") or r.get("paid"):
                stopped.setdefault(j, ("PAID REQUEST BLOCKED: " if r.get("paid") else "") + str(r.get("error")))
                return
            cache.put(k, {"judge": j, "prompt": p["id"], "order": order, **r})
            status = "ok" if r.get("scores") else ("ERROR " + str(r.get("error"))[:120] if r.get("error")
                                                   else "unparsable: " + repr(r.get("content", ""))[:120])
            log(f"{j} | {p['id']} | order {o}: {status} ({r.get('seconds', '-')} s)")

        # each provider gets its own pool, so a slow rate limit on one never holds up the other
        by_provider = {}
        for t in todo:
            by_provider.setdefault(split_judge(t[0])[0], []).append(t)

        def run_provider(item):
            provider, ts = item
            workers = cfg.get("providers", {}).get(provider, {}).get("workers", cfg["workers"])
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(run, ts))

        with ThreadPoolExecutor(len(by_provider)) as outer:
            list(outer.map(run_provider, by_provider.items()))

    scores = []
    for j, p, o, order, shown, k in tasks:
        r = cache.get(k)
        if r:
            scores += [{"judge": j, "prompt": p["id"], "order": o, "model": m, "score": s}
                       for m, s in zip(order, r["scores"])]
    with open(os.path.join(cmp_cfg["output_dir"], "scores.jsonl"), "w") as f:
        for s in scores:
            f.write(json.dumps(s) + "\n")
    res = analyse(scores, prompts, replies, cfg, judges)
    done = {j: sum(1 for t in tasks if t[0] == j and cache.get(t[5])) for j in judges}
    res["requests_done"] = {j: f"{done[j]}/{sum(t[0] == j for t in tasks)}" for j in judges}
    json.dump(res, open(os.path.join(cmp_cfg["output_dir"], "results.json"), "w"), indent=1, ensure_ascii=False)
    text = report(res)
    open(os.path.join(cmp_cfg["output_dir"], "report.md"), "w").write(text)
    print("\n" + text)
    print("requests done:", res["requests_done"])
    for j, err in stopped.items():
        kind = "STOPPED (a request was charged)" if str(err).startswith("PAID") else "DAILY LIMIT REACHED"
        print(f"\n!!! {kind} for {j}: {res['requests_done'][j]} requests done. Run again later "
              f"(or with another API key) to send the rest.\n    {str(err)[:200]}")


if __name__ == "__main__":
    main()
