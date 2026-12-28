"""The 14 phone photos of the printed example_1 sheet: shadow, glare, bent paper, rotations.

    python -m evaluate.photos        -> results/photos.json, results/photos_summary.md

Each photo is read in two ways:
  one picture  detect and read a single time; also with CLAHE or a background normalisation of
               the photo first, to see whether they would help
  tracker      20 equal frames through the live tracker (voting)
"""
import contextlib, io, json
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from ar_wordsearch.report import straighten
from ar_wordsearch.search import load_words, solve
from ar_wordsearch.tracker import Tracker
from evaluate.common import load_truth
from evaluate.T1.lighting import background_norm, clahe

FOLDER = "examples/Low-light Examples/"
FIRST = {"plain": lambda f: f, "clahe": clahe, "background": background_norm}

def right(matrix, truth):
    """Correct letters, 0 when the size is wrong."""
    if not matrix or (len(matrix), len(matrix[0])) != (len(truth), len(truth[0])):
        return 0
    return sum(a == b for x, y in zip(matrix, truth) for a, b in zip(x, y))

def one_picture(frame, words, truth):
    grid = detect(frame)
    if grid is None:
        return {"grid": None, "letters": 0, "words": 0}
    _, cells, found = solve(straighten(grid)[2], words)
    return {"grid": f"{grid.rows}x{grid.cols}", "letters": right([[c[0][0] for c in r] for r in cells], truth),
            "words": sum(bool(h) for h in found.values())}

def live(frame, words, truth):
    s = 1280 / max(frame.shape[:2])                                  # the size of a camera frame
    frame = cv.resize(frame, None, fx=s, fy=s, interpolation=cv.INTER_AREA)   # [L1 · cell 18]
    tracker = Tracker(words, threaded=False)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(20):
            tracker.update(frame)
    return {"state": tracker.state, "letters": right(tracker.matrix, truth),
            "words": sum(bool(h) for h in tracker.found.values()), "bent": tracker.bend is not None}

def main():
    truth, words = load_truth("examples/truth_example_1.txt"), load_words("examples/words.txt")
    rows = []
    for i in range(1, 15):
        photo = cv.imread(f"{FOLDER}{i}.jpg")
        row = {"photo": f"{i}.jpg", **{k: one_picture(f(photo), words, truth) for k, f in FIRST.items()},
               "tracker": live(photo, words, truth)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open("results/photos.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    names = {"plain": "one picture", "clahe": "one picture, CLAHE first",
             "background": "one picture, background normalisation first", "tracker": "live tracker, 20 frames"}
    lines = ["# 14 phone photos of the printed example_1 sheet", "",
             "Made by `python -m evaluate.photos`. 100 letters per photo; 8 of the 9 words are on the "
             "sheet (ROBOT is not).", "",
             "| | grid found | letters right (of 1400) | words found (of 112) |", "|---|---|---|---|"]
    for key, name in names.items():
        found = sum(r[key]["letters"] > 0 for r in rows)
        lines.append(f"| {name} | {found}/14 | {sum(r[key]['letters'] for r in rows)} | "
                     f"{sum(r[key]['words'] for r in rows)} |")
    wrong = [f"{r['photo']} {r['tracker']['letters']}/100" for r in rows if r["tracker"]["letters"] < 100]
    lines += ["", "Photos with a wrong letter in the live tracker: " + (", ".join(wrong) or "none") + "."]
    with open("results/photos_summary.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))

if __name__ == "__main__":
    main()
