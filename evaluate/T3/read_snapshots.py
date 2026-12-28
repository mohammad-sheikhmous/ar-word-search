"""T3 on your own photos.   python read_snapshots.py [folder]      (default: snapshots/)

1. Save frames with key s in the app (snapshot_*.png), or put any photos of the sheet in the folder.
2. Write the true letters of the sheet in <folder>/truth.txt: one grid row per line,
   letters with or without spaces, as the sheet is printed (upright).
3. Put the word list in <folder>/words.txt (else ./words.txt is used).
For every photo: grid found?, letters read (in the upright orientation found by solve),
accuracy against truth.txt, words found. A result picture is saved next to each photo.
All letters together give a confusion matrix: results/confusion_en_snapshots.csv/png
and a summary in results/t3_snapshots.json.
"""
import glob
import json
import os
import sys
import cv2 as cv
import numpy as np
from vision_project.ar_wordsearch.grid import detect
from vision_project.ar_wordsearch.report import read_and_draw
from vision_project.ar_wordsearch.search import load_words
from common import load_truth
from confusion import ALPHABET, heatmap, save_csv, top_pairs

folder = sys.argv[1] if len(sys.argv) > 1 else "snapshots"
words_file = os.path.join(folder, "words.txt")
words = load_words(words_file if os.path.exists(words_file) else "words.txt")
truth_file = os.path.join(folder, "truth.txt")
truth = load_truth(truth_file) if os.path.exists(truth_file) else None
index = {ch: i for i, ch in enumerate(ALPHABET)}
M = np.zeros((26, 27), int)                     # true letter x read letter ('?' last)
results = []
photos = [p for p in sorted(glob.glob(os.path.join(folder, "*.*")))
          if p.lower().endswith((".png", ".jpg", ".jpeg")) and "_result" not in p]
for path in photos:
    print("\n==", path)
    frame = cv.imread(path)
    grid = detect(frame)
    if grid is None:
        print("no grid found")
        results.append({"file": path, "grid": False})
        continue
    out, matrix = read_and_draw(frame, grid, words)
    base, ext = os.path.splitext(path)
    cv.imwrite(base + "_result" + ext, out)
    row = {"file": path, "grid": True, "size": [grid.rows, grid.cols], "matrix": matrix}
    if truth and (len(truth), len(truth[0])) == (len(matrix), len(matrix[0])):
        pairs = [(t, p) for t_row, p_row in zip(truth, matrix) for t, p in zip(t_row, p_row)]
        for t, p in pairs:
            if t in index:
                M[index[t], index.get(p, 26)] += 1
        row["accuracy"] = round(float(np.mean([t == p for t, p in pairs])), 4)
        print("accuracy", row["accuracy"])
    elif truth:
        print("grid size differs from truth.txt: not scored")
    results.append(row)

scored = [r["accuracy"] for r in results if "accuracy" in r]
summary = {"photos": len(results), "grid_found": sum(r["grid"] for r in results),
           "scored": len(scored), "mean_accuracy": round(float(np.mean(scored)), 4) if scored else None,
           "letters": int(M.sum()), "top_confusions": top_pairs(M) if M.sum() else []}
print(json.dumps(summary, indent=1))
os.makedirs("results", exist_ok=True)
json.dump({"summary": summary, "photos": results}, open("../../results/t3_snapshots.json", "w"), indent=1)
if M.sum():
    save_csv("../../results/confusion_en_snapshots.csv", M)
    cv.imwrite("../../results/confusion_en_snapshots.png", heatmap(M, title="own snapshots"))
