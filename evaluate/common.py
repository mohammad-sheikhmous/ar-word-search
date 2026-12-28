"""Helpers shared by the experiments (dev only)."""
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from ar_wordsearch.letters import read_grid
from ar_wordsearch.report import straighten

def load_truth(path):
    """Truth file: one grid row per line, letters separated by spaces (or not)."""
    with open(path, encoding="utf-8-sig") as f:
        return [list(line.replace(" ", "").strip()) for line in f if line.strip()]

def grid_accuracy(frame, truth):
    """Single-frame reading: detect the grid, read every cell, compare with the truth.
    Returns (accuracy, grid_found_with_right_size). Accuracy is 0 when the grid is not found."""
    g = detect(frame)
    if g is None or (g.rows, g.cols) != (len(truth), len(truth[0])):
        return 0.0, False
    cells = read_grid(straighten(g)[2])
    right = [cells[r][c][0][0] == truth[r][c] for r in range(g.rows) for c in range(g.cols)]
    return float(np.mean(right)), True

def example(name, folder="examples"):
    """(image, truth) of example_1 or example_2, or None if the files are missing."""
    img_path = os.path.join(folder, name)
    truth_path = os.path.join(folder, "truth_" + name.split(".")[0] + ".txt")
    if not (os.path.exists(img_path) and os.path.exists(truth_path)):
        return None
    return cv.imread(img_path), load_truth(truth_path)

def to_frame(img, scale=1.0, angle=0.0, border=cv.BORDER_REPLICATE):
    """Place an image in a 1280x720 frame: scaled and rotated about its centre."""
    h, w = img.shape[:2]
    M = cv.getRotationMatrix2D((w / 2, h / 2), angle, scale)          # [L1 · cell 22]
    M[:, 2] += (640 - w / 2, 360 - h / 2)
    return cv.warpAffine(img, M, (1280, 720), flags=cv.INTER_AREA, borderMode=border)
