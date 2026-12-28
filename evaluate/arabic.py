"""B1: how well are Arabic letters read, compared with English, and when are the dots lost?

    python -X utf8 -m evaluate.arabic       -> results/b1_arabic.json, confusion_ar_*.csv/png

1. Single cells, same conditions for both languages, fonts NOT used for the templates:
   accuracy per condition, Arabic group accuracy (step 1 only), and the Arabic confusion matrix.
2. Dots: for every cell size, the share of dotted letters whose dots are still found on the
   right side, letters without dots where a false dot is found, and errors caused by lost dots
   (right group, wrong letter, no dots seen).
3. Dot weight: how much the step-2 dot check helps.
4. Whole pipeline on the printed test sheet (examples/Arabic Examples/sheet.png) at several sizes in the frame.
"""
import json
import os
import cv2 as cv
import numpy as np
from ar_wordsearch import arabic, letters
from ar_wordsearch.grid import detect
from ar_wordsearch.search import load_words, solve
from ar_wordsearch.report import straighten
from evaluate.cells import available_ttf, cell, read_together
from evaluate.common import to_frame
from evaluate.confusion import confusion, heatmap, save_csv, top_pairs

SHEET = os.path.join("examples", "Arabic Examples")
FONT_DIR = os.environ.get("FONT_DIR", r"C:\Windows\Fonts")
AR_HOLDOUT = ["simpbdo", "tradbdo", "tahoma", "segoeui", "micross"]
AR_ALPHABET = arabic.ALPHABET
REF = "".join(AR_ALPHABET)            # Arabic cells: the largest letter fills 70 % of the cell
CONDITIONS = {"clean": {}, "cell 32px": {"px": 32}, "cell 24px": {"px": 24},
              "cell 20px": {"px": 20}, "cell 16px": {"px": 16}, "cell 12px": {"px": 12},
              "blur 1.0": {"blur": 1.0}, "blur 1.5": {"blur": 1.5}, "noise 15": {"noise": 15}}

def ar_samples():
    out = []
    for f in AR_HOLDOUT:
        for cond, kw in CONDITIONS.items():
            for i, ch in enumerate(AR_ALPHABET):
                img = cell(ch, os.path.join(FONT_DIR, f + ".ttf"), height=0.7, ref=REF, seed=i, **kw)
                out.append((ch, img, f"{f} / {cond}"))
    return out

def en_samples():
    out = []
    for name, path in available_ttf().items():
        for cond, kw in CONDITIONS.items():
            for i in range(26):
                out.append((chr(65 + i), cell(chr(65 + i), path, seed=i, **kw), f"{name} / {cond}"))
    return out

def read_all(samples, module):
    """All letters of one font under one condition are read together, as one sheet."""
    groups, out = {}, [None] * len(samples)
    for i, s in enumerate(samples):
        groups.setdefault(s[2], []).append(i)
    for members in groups.values():
        for i, read in zip(members, read_together([samples[i][1] for i in members], module)):
            out[i] = read
    return out

def by_condition(samples, reads, test):
    groups = {}
    for s, r in zip(samples, reads):
        groups.setdefault(s[2].split(" / ")[1], []).append(test(s, r))
    return {k: round(float(np.mean(v)), 4) for k, v in groups.items()}

def group_of(ch):
    return arabic.LETTERS[AR_ALPHABET.index(ch)][1] if ch in AR_ALPHABET else None

def dot_check(samples, reads):
    """Per condition: dots found on the right side (dotted letters), false dots (letters
    without dots), and how many errors were 'right group, wrong letter, dots lost'."""
    rows = {}
    for (t, img, d), candidates in zip(samples, reads):
        cond = d.split(" / ")[1]
        _, _, n, where = arabic.LETTERS[AR_ALPHABET.index(t)]
        split = arabic.segment(img)
        dots = [] if split is None else split[1]
        side = None if split is None else arabic.dot_side(dots, split[0])
        read = candidates[0][0]
        r = rows.setdefault(cond, {"dotted": 0, "dots_found": 0, "plain": 0, "false_dots": 0,
                                   "errors": 0, "errors_lost_dots": 0, "errors_wrong_group": 0})
        if n:
            r["dotted"] += 1
            r["dots_found"] += bool(dots) and side == where
        else:
            r["plain"] += 1
            r["false_dots"] += bool(dots) and t != "ك"           # kaf's inner mark is no dot
        if read != t:
            r["errors"] += 1
            if group_of(read) == group_of(t):
                r["errors_lost_dots"] += n > 0 and not dots
            else:
                r["errors_wrong_group"] += 1
    for r in rows.values():
        r["dots_found_percent"] = round(100 * r["dots_found"] / max(r["dotted"], 1), 1)
        r["false_dots_percent"] = round(100 * r["false_dots"] / max(r["plain"], 1), 1)
    return rows

def sheet_sizes():
    page = cv.imread(os.path.join(SHEET, "sheet.png"))
    if page is None:
        return []
    with open(os.path.join(SHEET, "truth.txt"), encoding="utf-8") as f:
        truth = [line.split() for line in f if line.strip()]
    words = load_words(os.path.join(SHEET, "words.txt"))
    out = []
    for cell_px in (48, 42, 36, 30, 26, 22, 19, 16, 14, 12):
        frame = to_frame(page, cell_px / 100, 10, border=cv.BORDER_CONSTANT)
        frame[frame.sum(axis=2) == 0] = 110                        # grey desk
        g = detect(frame)
        row = {"cell_px": cell_px, "grid_found": g is not None}
        if g is not None and (g.rows, g.cols) == (10, 10):
            _, cells, found = solve(straighten(g)[2], words)
            row["letters_correct"] = sum(cells[r][c][0][0] == truth[r][c]
                                         for r in range(10) for c in range(10))
            row["words_found"] = sum(v is not None for v in found.values())
        out.append(row)
        print(row)
    return out

def main():
    os.makedirs("results", exist_ok=True)
    ar, en = ar_samples(), en_samples()
    ar_reads, en_reads = read_all(ar, arabic), read_all(en, letters)
    right = lambda s, r: s[0] == r[0][0]
    result = {
        "fonts": {"arabic_holdout": AR_HOLDOUT, "english_holdout": list(available_ttf())},
        "accuracy_by_condition": {"english": by_condition(en, en_reads, right),
                                  "arabic": by_condition(ar, ar_reads, right),
                                  "arabic_group_only": by_condition(
                                      ar, ar_reads, lambda s, r: group_of(r[0][0]) == group_of(s[0]))},
        "top3_arabic": round(float(np.mean([s[0] in [c for c, _ in r] for s, r in zip(ar, ar_reads)])), 4),
        "dots": dot_check(ar, ar_reads),
    }
    weights = {}
    for w in (0.0, 0.05, 0.1, 0.2):
        arabic.DOT_WEIGHT = w
        weights[str(w)] = round(float(np.mean([right(s, r) for s, r in zip(ar, read_all(ar, arabic))])), 4)
    arabic.DOT_WEIGHT = 0.1
    result["dot_weight_sweep"] = weights
    clean = [i for i, s in enumerate(ar) if s[2].endswith("clean") or s[2].endswith("32px")
             or s[2].endswith("24px")]
    M = confusion([ar[i] for i in clean], [ar_reads[i] for i in clean], AR_ALPHABET)
    result["top_confusions_arabic"] = top_pairs(M, AR_ALPHABET)
    save_csv("results/confusion_ar_holdout.csv", M, AR_ALPHABET)
    cv.imwrite("results/confusion_ar_holdout.png",
               heatmap(M, [str(i + 1) for i in range(28)], title="Arabic hold-out, letter numbers"))
    result["arabic_letter_numbers"] = {str(i + 1): ch for i, ch in enumerate(AR_ALPHABET)}
    result["sheet_by_cell_size"] = sheet_sizes()
    with open("results/b1_arabic.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "arabic_letter_numbers"},
                     indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
