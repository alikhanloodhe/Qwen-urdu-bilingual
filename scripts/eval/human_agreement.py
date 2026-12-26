"""Compare human ratings (filled-in copies of rating_sheet.xlsx) with the LLM judges' scores.
Needs openpyxl (pip install openpyxl); not in requirements.txt, which the Kaggle notebooks install.

  python scripts/eval/human_agreement.py outputs/eval/human/rating_sheet_ali.xlsx outputs/eval/human/rating_sheet_sara.xlsx

For the 20 rated prompts it reports, per source (each rater, the human mean, each judge, the judge mean):
the mean score per model, and how well each source agrees with the human mean (a rater is compared
with the other raters' mean, so their own scores do not count twice):
  pairwise   share of model pairs within a prompt ranked the same way (ties left out)
  spearman   rank correlation over all (prompt, model) scores
With two or more raters it also reports agreement between raters, the ceiling a judge can be expected
to reach. Writes outputs/eval/human/agreement.md and agreement.json.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np
from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(__file__))
from run_judge import correlation, ranks       # noqa: E402


def read_sheet(path: str, key: dict) -> tuple[str, dict]:
    ws = load_workbook(path, data_only=True)["Ratings"]
    rater = str(ws["C2"].value or os.path.basename(path)).strip()
    scores, item = {}, None
    for r in range(key["first_row"], ws.max_row + 1):
        label, letter, score = ws.cell(row=r, column=1).value, ws.cell(row=r, column=5).value, ws.cell(row=r, column=7).value
        item = str(label) if label is not None else item
        if item in key["items"] and letter and isinstance(score, (int, float)):
            info = key["items"][item]
            scores[(info["prompt_id"], info["letters"][letter])] = float(score)
    return rater, scores


def agreement(a: dict, b: dict) -> dict:
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return {"n": len(common), "pairwise": None, "spearman": None}
    same = total = 0
    by_prompt = {}
    for p, m in common:
        by_prompt.setdefault(p, []).append(m)
    for p, ms in by_prompt.items():
        for i, x in enumerate(ms):
            for y in ms[i + 1:]:
                da, db = np.sign(a[(p, x)] - a[(p, y)]), np.sign(b[(p, x)] - b[(p, y)])
                if da and db:
                    total += 1
                    same += da == db
    return {"n": len(common), "pairwise": round(same / total, 3) if total else None, "pairs": total,
            "spearman": correlation(ranks([a[k] for k in common]), ranks([b[k] for k in common]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sheets", nargs="+")
    ap.add_argument("--key", default="outputs/eval/human/rating_key.json")
    ap.add_argument("--scores", default="outputs/eval/judge/scores.jsonl")
    ap.add_argument("--out-dir", default="outputs/eval/human")
    args = ap.parse_args()
    key = json.load(open(args.key))
    raters = dict(read_sheet(p, key) for p in args.sheets)
    for name, s in raters.items():
        print(f"{name}: {len(s)} of {4 * len(key['items'])} replies scored")

    judge_cells = {}
    if not os.path.exists(args.scores):
        print(f"no judge scores at {args.scores} (run scripts/eval/run_judge.py first): humans only")
    for line in (open(args.scores) if os.path.exists(args.scores) else []):
        s = json.loads(line)
        judge_cells.setdefault(s["judge"], {}).setdefault((s["prompt"], s["model"]), []).append(s["score"])
    judges = {j: {k: statistics.fmean(v) for k, v in cells.items()} for j, cells in judge_cells.items()}
    rated = {(v["prompt_id"], m) for v in key["items"].values() for m in v["letters"].values()}

    def mean_of(sources):
        keys = set.intersection(*(set(s) for s in sources)) & rated
        return {k: statistics.fmean(s[k] for s in sources) for k in keys}

    human = mean_of(list(raters.values()))
    sources = {**{f"rater: {n}": s for n, s in raters.items()}, "HUMAN MEAN": human}
    sources.update({f"judge: {j}": {k: v for k, v in s.items() if k in rated} for j, s in judges.items()})
    if judges:
        sources["JUDGE MEAN"] = mean_of(list(judges.values()))
    models = sorted({m for _, m in rated})

    def others_mean(name):
        """A rater is compared with the other raters only, so their own scores do not inflate the result."""
        rest = [s for n, s in raters.items() if f"rater: {n}" != name]
        return mean_of(rest) if rest else {}

    res = {"raters": list(raters), "items": len(key["items"]), "sources": {}}
    for name, s in sources.items():
        res["sources"][name] = {
            "mean_score": {m: round(statistics.fmean([v for (p, mm), v in s.items() if mm == m]), 2)
                           if any(mm == m for _, mm in s) else None for m in models},
            "vs_human_mean": None if name == "HUMAN MEAN" else agreement(s, others_mean(name) if name.startswith("rater: ") else human)}
    names = list(raters)
    res["inter_rater"] = {f"{a} vs {b}": agreement(raters[a], raters[b])
                          for i, a in enumerate(names) for b in names[i + 1:]}

    lines = [f"# Human ratings vs LLM judges\n\n{len(raters)} rater(s), {len(key['items'])} prompts x 4 replies. "
             "Agreement is measured against the mean of the human raters (for a rater: the mean of the other raters).\n",
             "| source | " + " | ".join(models) + " | pairwise agreement | Spearman |",
             "|---|" + "---|" * (len(models) + 2)]
    for name, r in res["sources"].items():
        a = r["vs_human_mean"] or {}
        lines.append(f"| {name} | " + " | ".join(str(r["mean_score"][m]) for m in models)
                     + f" | {a.get('pairwise', '—')} | {a.get('spearman', '—')} |")
    if res["inter_rater"]:
        lines.append("\n## Agreement between raters\n")
        for k, a in res["inter_rater"].items():
            lines.append(f"- {k}: pairwise {a['pairwise']} ({a.get('pairs')} pairs), Spearman {a['spearman']}")
    text = "\n".join(lines) + "\n"
    os.makedirs(args.out_dir, exist_ok=True)
    open(os.path.join(args.out_dir, "agreement.md"), "w").write(text)
    json.dump(res, open(os.path.join(args.out_dir, "agreement.json"), "w"), indent=1)
    print("\n" + text)


if __name__ == "__main__":
    main()
