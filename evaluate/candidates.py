"""Check of the detector's shape filter on real photos (min contour area 1.5 % of the frame).

    python -m evaluate.candidates        -> results/photos_candidates.json

1. Every 4-corner candidate shape in every photo is tested on its own: which candidates
   (paper edge, frame, text blocks) pass the lattice test, and with which size?
2. Crops of the photos that contain printed text but no grid (title, word list, paper
   margin) must give no grid.
"""
import json
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import analyse, detect, order_corners
from ar_wordsearch.preprocess import ratio_ink

def candidates(frame, width=640):
    """Same steps as grid.detect, but returns every candidate with its own result."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    s = min(1.0, width / gray.shape[1])
    small = cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    contours, _ = cv.findContours(ratio_ink(small, 0.08, 8), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv.contourArea(c) / small.size
        if area < 0.015:
            continue
        q = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)
        if len(q) != 4 or not cv.isContourConvex(q):
            out.append({"area_percent": round(100 * area, 1), "quad": False})
            continue
        pts = order_corners(q.reshape(4, 2).astype(np.float32) / s)
        pts = cv.cornerSubPix(gray, pts.copy(), (5, 5), (-1, -1),       # as in grid.detect
                              (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 0.05))
        g = analyse(gray, pts)
        out.append({"area_percent": round(100 * area, 1), "quad": True,
                    "grid": None if g is None else f"{g.rows}x{g.cols}"})
    return out

def text_crops(frame, grid):
    """Parts of the photo outside the grid frame: above, below, left, right of it."""
    h, w = frame.shape[:2]
    x0, y0 = np.maximum(grid.corners.min(axis=0).astype(int), 0)
    x1, y1 = np.minimum(grid.corners.max(axis=0).astype(int), (w, h))
    parts = {"above": frame[:y0], "below": frame[y1:], "left": frame[:, :x0], "right": frame[:, x1:]}
    return {k: v for k, v in parts.items() if min(v.shape[:2]) > 200}

def main():
    report = []
    for i in range(1, 15):
        frame = cv.imread(f"examples/Low-light Examples/{i}.jpg")
        cands = candidates(frame)
        g = detect(frame)
        crops = {}
        if g is not None:
            crops = {k: detect(v) is None for k, v in text_crops(frame, g).items()}
        row = {"photo": f"{i}.jpg", "candidates": cands,
               "candidates_passing": [c for c in cands if c.get("grid")],
               "crops_without_grid_rejected": crops}
        report.append(row)
        print(row["photo"], "candidates", len(cands), "passing", row["candidates_passing"], "crops rejected", crops)
    json.dump(report, open("results/photos_candidates.json", "w"), indent=1)

if __name__ == "__main__":
    main()
