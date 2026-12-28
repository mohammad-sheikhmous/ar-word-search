"""T1 filter study v2: Gaussian / Median / Bilateral against noise and motion blur.

    python -m evaluate.T1.filters       -> results/T1/t1_filters.json, results/T1/t1_filters.csv

For each sheet, noise and filter: PSNR against the clean frame, time (ms), whether the grid is
still found, and the letter-reading accuracy of one frame (detect + read every cell).
Sheets: a synthetic 12x12 sheet and the two example photos placed in a 1280x720 frame.
"""
import csv
import json
import os
import time
import cv2 as cv
import numpy as np
from ar_wordsearch.preprocess import FILTERS, motion_blur
from evaluate.common import example, grid_accuracy, to_frame
from tests.synth import grid_letters, sheet

def noises(gray, rng):
    sp = gray.copy()
    u = rng.random(gray.shape)
    sp[u < .02], sp[u > .98] = 0, 255
    return {"clean": gray,
            "gaussian noise 20": np.clip(gray + rng.normal(0, 20, gray.shape), 0, 255).astype(np.uint8),
            "salt and pepper 4%": sp,
            "motion blur 9px 0deg": motion_blur(gray, 9, 0),
            "motion blur 9px 45deg": motion_blur(gray, 9, 45),
            "motion blur 9px 90deg": motion_blur(gray, 9, 90)}

def sheets():
    out = {"synthetic 12x12": (sheet(12, 10, 20), grid_letters(12, 0))}
    for name, scale in (("example_1.png", 0.45), ("example_2.jpg", 0.75)):
        ex = example(name)
        if ex:
            out[name] = (to_frame(ex[0], scale), ex[1])
    return out

def main():
    rng = np.random.default_rng(0)
    rows = []
    for sheet_name, (frame, truth) in sheets().items():
        clean = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        for noise, img in noises(clean, rng).items():
            for name, f in FILTERS.items():
                start = time.perf_counter()
                for _ in range(5):
                    out = f(img)
                ms = (time.perf_counter() - start) * 1000 / 5
                acc, found = grid_accuracy(cv.cvtColor(out, cv.COLOR_GRAY2BGR), truth)
                rows.append({"sheet": sheet_name, "noise": noise, "filter": name,
                             "psnr_db": round(cv.PSNR(clean, out), 2) if noise != "clean" or name != "none" else None,
                             "ms": round(ms, 2), "grid_found": found, "read_accuracy": round(acc, 4)})
                print(rows[-1])
    os.makedirs("results/T1", exist_ok=True)
    with open("results/T1/t1_filters.json", "w") as f:
        json.dump(rows, f, indent=1)
    with open("results/T1/t1_filters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
