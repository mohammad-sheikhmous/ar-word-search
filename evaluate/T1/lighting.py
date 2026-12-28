"""T1/T4: uneven lighting. Otsu vs adaptive threshold, and does CLAHE or background
normalisation help the whole pipeline?

    python -m evaluate.T1.lighting      -> results/T1/t1_lighting.json

1. IoU of the ink mask (Otsu / adaptive) against the ink of the evenly lit sheet.
2. Single-frame grid detection + reading accuracy under a shadow (a dark gradient plus the
   soft shadow of a hand), with three optional normalisations of the whole frame first:
   CLAHE (not in lectures), background normalisation (divide by a heavy blur, not in
   lectures) and luminance equalisation [L2/3 · cell 17]. A normalisation is worth adding
   only if it raises these numbers.
"""
import json
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.preprocess import binarize, otsu, ratio_ink
from ar_wordsearch.grid import detect
from evaluate.common import example, grid_accuracy, to_frame
from tests.synth import grid_letters, sheet

def shadow(img, strength):
    """Multiply by a left-to-right gradient (1-strength .. 1) and a soft dark ellipse."""
    h, w = img.shape[:2]
    light = np.tile(np.linspace(1 - strength, 1, w, dtype=np.float32), (h, 1))
    blob = np.zeros((h, w), np.float32)
    cv.ellipse(blob, (int(w * .55), int(h * .45)), (int(w * .12), int(h * .35)), 25, 0, 360, 1, -1)
    light *= 1 - 0.6 * strength * cv.GaussianBlur(blob, (0, 0), 25)
    return np.clip(img * (light[..., None] if img.ndim == 3 else light), 0, 255).astype(np.uint8)

def clahe(frame):                                                   # not in lectures
    lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
    lab[..., 0] = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv.cvtColor(lab, cv.COLOR_LAB2BGR)

def background_norm(frame):                                         # not in lectures
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(np.float32)
    background = cv.GaussianBlur(gray, (0, 0), 25)
    out = np.clip(gray / np.maximum(background, 1) * 200, 0, 255).astype(np.uint8)
    return cv.cvtColor(out, cv.COLOR_GRAY2BGR)

def equalize_luminance(frame):                                      # [L2/3 · cell 17]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hsv[..., 2] = cv.equalizeHist(hsv[..., 2])
    return cv.cvtColor(hsv, cv.COLOR_HSV2BGR)

NORMALISE = {"none": lambda f: f, "clahe": clahe, "background": background_norm,
             "equalize": equalize_luminance}

def iou(a, b):
    return round(float((a & b).sum() / max((a | b).sum(), 1)), 3)

def grid_area(frame):
    """Mask of the grid (from a detection on the evenly lit frame). The IoU is measured only
    here: over the whole frame, Otsu's split between paper and desk would dominate."""
    g = detect(frame)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv.fillConvexPoly(mask, np.int32(g.corners), 1)
    return mask > 0

def main():
    out = {"iou": {}, "pipeline": []}
    sheets = {"synthetic 12x12": (sheet(12, 10, 20), grid_letters(12, 0))}
    for name, scale in (("example_1.png", 0.45), ("example_2.jpg", 0.75)):
        ex = example(name)
        if ex:
            sheets[name] = (to_frame(ex[0], scale), ex[1])
    for name, (frame, truth) in sheets.items():
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        area = grid_area(frame)
        truth_ink = (binarize(gray) > 0) & area          # reference: adaptive, even light
        for strength in (0.0, 0.5, 0.75):
            dark = shadow(gray, strength)
            out["iou"][f"{name} | shadow {strength}"] = {
                "otsu": iou((otsu(dark) > 0) & area, truth_ink),
                "adaptive": iou((binarize(dark) > 0) & area, truth_ink),
                "bradley_adaptive": iou((ratio_ink(dark, 0.15, 16) > 0) & area, truth_ink)
                }
        for strength in (0.0, 0.5, 0.75, 0.9):
            dark = shadow(frame, strength)
            for norm, f in NORMALISE.items():
                acc, found = grid_accuracy(f(dark), truth)
                out["pipeline"].append({"sheet": name, "shadow": strength, "normalise": norm,
                                        "grid_found": found, "read_accuracy": round(acc, 4)})
                print(out["pipeline"][-1])
    print(json.dumps(out["iou"], indent=1))
    os.makedirs("results", exist_ok=True)
    with open("results/T1/t1_lighting.json", "w") as f:
        json.dump(out, f, indent=1)
    cv.imwrite("results/T1/t1_shadow_example.png", cv.resize(shadow(sheets[list(sheets)[-1]][0], 0.75),
                                                          (640, 360)))

if __name__ == "__main__":
    main()
