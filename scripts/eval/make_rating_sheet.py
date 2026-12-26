"""Human rating sheet: 20 of the judge prompts, each with the 4 models' replies, anonymised and shuffled.
Needs openpyxl (pip install openpyxl); not in requirements.txt, which the Kaggle notebooks install.

  python scripts/eval/make_rating_sheet.py          # -> outputs/eval/human/rating_sheet.xlsx + rating_key.json

People rate every reply 1-10 with the same rubric the LLM judges use; scripts/eval/human_agreement.py
then compares their scores with the judges'. The key (which letter is which model) is written to a
separate file: do not give it to the raters.
Choices made here (not from the brief): 20 prompts, stratified by task so every task and both reply
languages appear; replies shuffled with their own seed, independent of the judges' orders.
"""
import argparse
import json
import os
import random

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from urdu_llm.eval.judge import JUDGE_SYSTEM

PER_TASK = {"ur_qa": 3, "ur_summarization": 3, "ur_to_en": 2, "en_to_ur": 3,
            "en_qa": 3, "en_summarization": 2, "switch_to_en": 2, "switch_to_ur": 2}     # 20 prompts
LANG = {"ur": "Urdu", "en": "English"}
TASK_LABEL = {"qa": "Question answering", "summarization": "Summarisation", "translation": "Translation",
              "language_switch": "Language switch (answer the last message)"}
FONT, BOLD = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
TITLE = Font(name="Arial", size=14, bold=True)
INPUT_FILL = PatternFill("solid", fgColor="FFFF00")           # cells to fill in
EXAMPLE_FILL = PatternFill("solid", fgColor="E7E6E6")
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
THIN = Side(style="thin", color="999999")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
# readingOrder 0 = "context": each cell's direction follows its first letter (Urdu right-to-left)
WRAP = Alignment(wrap_text=True, vertical="top", readingOrder=0)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def conversation(messages: list[dict]) -> str:
    if len(messages) == 1:
        return messages[0]["content"]
    names = {"user": "USER", "assistant": "ASSISTANT"}
    return "\n\n".join(f"[{names[m['role']]}]\n{m['content']}" for m in messages)


def height(text: str, chars_per_line: int) -> float:
    lines = sum(max(1, -(-len(part) // chars_per_line)) for part in text.split("\n"))
    return min(409, 15 * lines + 6)          # Excel's row-height limit is 409 points


def instructions(ws):
    ws.column_dimensions["A"].width = 120
    rows = [
        ("Human rating sheet: Urdu–English assistant comparison", TITLE),
        ("", FONT),
        ("What to do", BOLD),
        ("1. Open the 'Ratings' tab and type your name in cell C2.", FONT),
        ("2. Each item shows a prompt (for 'language switch' items, a short conversation: answer only its LAST "
         "user message) and four replies, A–D, from four different models in a random order.", FONT),
        ("3. Give every reply a score from 1 to 10 in the yellow 'Score' column, using the rubric below. "
         "A note is optional but helpful for bad replies (e.g. 'wrong fact', 'Persian, not Urdu').", FONT),
        ("4. Judge each reply on its own merits. Do not guess which model wrote it; do not prefer longer replies.", FONT),
        ("5. Rows 5–8 are a filled-in EXAMPLE (grey); real items start at item 1. "
         "Rate alone, without discussing with other raters, and do not search for answers you do not know: "
         "mark a reply as 'unsure' in the note instead.", FONT),
        ("", FONT),
        ("Rubric (the same instructions the LLM judges receive)", BOLD),
        (JUDGE_SYSTEM.split("Answer with JSON")[0].strip(), FONT),
        ("", FONT),
        ("Score guide", BOLD),
        ("9–10: correct, complete, natural, in the right language.   6–8: right language and mostly correct, "
         "with small errors or omissions.   4–5: partly correct or partly off-task.   1–3: wrong language, "
         "garbled/repetitive, evasive, or seriously wrong.", FONT),
    ]
    for i, (text, font) in enumerate(rows, 1):
        c = ws.cell(row=i, column=1, value=text)
        c.font, c.alignment = font, Alignment(wrap_text=True, vertical="top")
        if len(text) > 120:
            ws.row_dimensions[i].height = height(text, 120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval/judge.yaml")
    ap.add_argument("--calibration", default="configs/eval/judge_calibration.yaml")
    ap.add_argument("--out-dir", default="outputs/eval/human")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    prompts = [json.loads(line) for line in open(cfg["prompts"]["path"], encoding="utf-8")]
    gen_dir = cfg["generation"]["output_dir"]
    models = list(cfg["generation"]["models"])
    replies = {m: {r["id"]: r["reply"] for r in map(json.loads, open(os.path.join(gen_dir, f"{m}.jsonl"),
                                                                       encoding="utf-8"))} for m in models}
    rng = random.Random(args.seed)
    chosen = []
    for task, n in PER_TASK.items():
        pool = [p for p in prompts if p["id"].rsplit("-", 1)[0] == task]
        chosen += rng.sample(pool, n)
    rng.shuffle(chosen)

    wb = Workbook()
    instructions(wb.active)
    wb.active.title = "Instructions"
    ws = wb.create_sheet("Ratings")
    widths = {"A": 7, "B": 22, "C": 14, "D": 60, "E": 8, "F": 70, "G": 10, "H": 28}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    ws["A1"], ws["A1"].font = "Ratings: give every reply a score (yellow cells). Rubric: see 'Instructions'.", TITLE
    ws["A2"], ws["A2"].font = "Rater:", BOLD
    ws["C2"].fill, ws["C2"].border = INPUT_FILL, BOX
    ws.merge_cells("C2:D2")
    ws["F2"], ws["F2"].font = "Scored so far (of 80):", BOLD
    ws["F2"].alignment = Alignment(horizontal="right")
    head = ["Item", "Task", "Reply should be in", "Prompt / conversation", "Reply", "Reply text",
            "Score (1–10)", "Note (optional)"]
    for j, h in enumerate(head, 1):
        c = ws.cell(row=4, column=j, value=h)
        c.font, c.fill, c.alignment, c.border = BOLD, HEAD_FILL, CENTER, BOX
    ws.freeze_panes = "A5"

    def write_item(row, label, task, lang, prompt_text, rows, example=False):
        for k, (letter, text, score, note) in enumerate(rows):
            r = row + k
            values = [label, task, lang, prompt_text if k == 0 else None, letter, text, score, note]
            for j, v in enumerate(values, 1):
                if j == 4 and k > 0:
                    continue
                c = ws.cell(row=r, column=j, value=v)
                c.font, c.border = FONT, BOX
                c.alignment = WRAP if j in (4, 6, 8) else CENTER
                if example:
                    c.fill = EXAMPLE_FILL
                elif j in (7, 8):
                    c.fill = INPUT_FILL
            ws.row_dimensions[r].height = max(height(text, 75), height(prompt_text, 62) / len(rows), 30)
        for col in "ABC":
            ws.merge_cells(f"{col}{row}:{col}{row + len(rows) - 1}")
        ws.merge_cells(f"D{row}:D{row + len(rows) - 1}")
        return row + len(rows)

    # one worked example, from the hand-written calibration set (not one of the 20 items)
    cal = next(it for it in yaml.safe_load(open(args.calibration, encoding="utf-8"))["items"] if it["id"] == "en_qa")
    row = write_item(5, "EXAMPLE", "Question answering", "English", conversation(cal["messages"]), [
        ("A", cal["good"], 10, "correct and clear"),
        ("B", cal["wrong_language"], 2, "answers in Urdu, not English"),
        ("C", cal["wrong_fact"], 2, "confident but wrong fact"),
        ("D", cal["unhelpful"], 2, "avoids the question"),
    ], example=True)

    key, first_score_row = {}, row
    for i, p in enumerate(chosen, 1):
        order = list(models)
        rng.shuffle(order)
        key[str(i)] = {"prompt_id": p["id"], "letters": dict(zip("ABCD", order))}
        row = write_item(row, i, TASK_LABEL[p["task"]], LANG[p["expect_lang"]], conversation(p["messages"]),
                         [(letter, replies[m][p["id"]] or "(empty reply)", None, None)
                          for letter, m in zip("ABCD", order)])
    last = row - 1
    ws["G2"] = f"=COUNT(G{first_score_row}:G{last})"
    ws["G2"].font, ws["G2"].alignment = BOLD, Alignment(horizontal="center")
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="10", allow_blank=True,
                        showErrorMessage=True, errorTitle="Score", error="Enter a whole number from 1 to 10.")
    ws.add_data_validation(dv)
    dv.add(f"G{first_score_row}:G{last}")

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "rating_sheet.xlsx")
    wb.save(out)
    json.dump({"seed": args.seed, "first_row": first_score_row, "items": key},
              open(os.path.join(args.out_dir, "rating_key.json"), "w"), indent=1)
    print(f"{len(chosen)} items, rows {first_score_row}-{last} -> {out} (key: rating_key.json, keep it from raters)")


if __name__ == "__main__":
    main()
