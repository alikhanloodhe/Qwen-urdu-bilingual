"""Tables of the held-out bits per byte, plus paired bootstrap intervals for the configured comparisons.

  python scripts/eval/ppl_report.py --config configs/eval/ppl.yaml [--dir outputs/kaggle/eval_ppl]

Reads <dir>/<model>/ppl.json and per_doc.npz (from eval_ppl.py), writes <dir>/report.md and
<dir>/comparisons.json, and prints the report.
"""
import argparse
import json
import os

import numpy as np

from urdu_llm.cpt.train import load_config
from urdu_llm.eval.ppl import bootstrap_bpb_diff


def table(models, results, sets, key, fmt):
    lines = ["| model | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for m in models:
        cells = []
        for s in sets:
            v = results[m]["sets"].get(s, {}).get(key)
            cells.append(fmt.format(v) if v is not None else "–")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/ppl.yaml")
    ap.add_argument("--dir", help="results folder (default: the config's output_dir)")
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = args.dir or cfg["output_dir"]
    models = [m for m in cfg["models"] if os.path.exists(os.path.join(root, m, "ppl.json"))]
    if not models:
        raise SystemExit(f"no results under {root}")
    results = {m: json.load(open(os.path.join(root, m, "ppl.json"))) for m in models}
    docs = {m: np.load(os.path.join(root, m, "per_doc.npz")) for m in models}
    sets = [s for s in results[models[0]]["sets"]]
    labels = cfg.get("set_labels", {})

    out = ["# Held-out bits per byte (lower is better)", "",
           "Every model reads the same text with its own tokenizer, so bits per byte and word perplexity "
           "compare across tokenizers; token perplexity does not (it is listed only for reference).", ""]
    out += ["Sets: " + "; ".join(f"`{s}` = {labels.get(s, s)} "
                                  f"({results[models[0]]['sets'][s]['documents']} docs)" for s in sets), ""]
    out += ["## Bits per byte", "", table(models, results, sets, "bpb", "{:.4f}"), ""]
    out += ["## Word perplexity", "", table(models, results, sets, "word_ppl", "{:.2f}"), ""]
    out += ["## Token perplexity (tokenizer-dependent)", "", table(models, results, sets, "token_ppl", "{:.2f}"), ""]

    comparisons = {}
    pairs = [p for p in cfg.get("pairs", []) if p[0] in models and p[1] in models]
    if pairs:
        out += ["## Paired comparisons", "",
                "Difference in bits per byte, A − B (negative = A better), with a 95% paired bootstrap "
                f"interval over documents ({args.samples} resamples); relative change in brackets.", "",
                "| A vs B | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
        for a, b in pairs:
            cells = []
            for s in sets:
                r = bootstrap_bpb_diff(docs[a][f"{s}__nll"], docs[a][f"{s}__bytes"],
                                       docs[b][f"{s}__nll"], docs[b][f"{s}__bytes"], n=args.samples)
                comparisons[f"{a}_vs_{b}/{s}"] = r
                sig = "" if r["ci95"][0] <= 0 <= r["ci95"][1] else " *"
                cells.append(f"{r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] ({r['rel']:+.1%}){sig}")
            out.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")
        out += ["", "\\* the interval excludes 0."]

    text = "\n".join(out) + "\n"
    open(os.path.join(root, "report.md"), "w").write(text)
    json.dump(comparisons, open(os.path.join(root, "comparisons.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
