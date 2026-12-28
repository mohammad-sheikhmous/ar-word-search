import csv
import json
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from evaluate.common import example, grid_accuracy, to_frame
from tests.synth import grid_letters, sheet

def cell_px(frame, n):
    """Cell side in the image, from the detected grid (None if not found)."""
    g = detect(frame)
    if g is None:
        return None
    side = np.linalg.norm(g.corners - np.roll(g.corners, -1, axis=0), axis=1).mean()
    return float(side / n)

def main():
    rows = []
    for zoom in np.linspace(0.68, 0.14, 19):                       # synthetic 12x12
        frame, truth = sheet(12, 0, 0, seed=4, zoom=zoom), grid_letters(12, 4)
        acc, found = grid_accuracy(frame, truth)
        rows.append({"sheet": "synthetic 12x12", "cell_px": round(580 / 12 * zoom, 1),
                     "grid_found": found, "read_accuracy": round(acc, 4)})
    for name in ("example_1.png", "example_2.jpg"):
        ex = example(name)
        if not ex:
            continue
        img, truth = ex
        n = len(truth)
        ref = cell_px(img, n)                                       # cell size at scale 1
        for scale in np.geomspace(1.0, 0.12, 22):
            frame = to_frame(img, scale)
            acc, found = grid_accuracy(frame, truth)
            rows.append({"sheet": name, "cell_px": round(ref * scale, 1),
                         "grid_found": found, "read_accuracy": round(acc, 4)})
    summary = {}
    for name in dict.fromkeys(r["sheet"] for r in rows):
        mine = [r for r in rows if r["sheet"] == name]
        def smallest(test):
            ok = [r["cell_px"] for r in mine if test(r)]
            return min(ok) if ok else None
        summary[name] = {"smallest_cell_px_grid_found": smallest(lambda r: r["grid_found"]),
                         "smallest_cell_px_100pct": smallest(lambda r: r["read_accuracy"] == 1),
                         "smallest_cell_px_95pct": smallest(lambda r: r["read_accuracy"] >= .95),
                         "smallest_cell_px_80pct": smallest(lambda r: r["read_accuracy"] >= .8)}
    for r in rows:
        print(r)
    print(json.dumps(summary, indent=1))
    os.makedirs("results", exist_ok=True)
    with open("results/t4_cell_size.json", "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    with open("results/t4_cell_size.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
