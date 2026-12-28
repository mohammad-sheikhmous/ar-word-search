"""Confusion-matrix helpers (evaluate/arabic.py, read_snapshots.py)."""
import csv

import cv2 as cv
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def confusion(samples, reads, alphabet=ALPHABET):
    """Return true-by-read counts, with one final column for unreadable '?'."""
    index = {letter: i for i, letter in enumerate(alphabet)}
    matrix = np.zeros((len(alphabet), len(alphabet) + 1), dtype=int)
    for (truth, *_), candidates in zip(samples, reads):
        pred = candidates[0][0]
        if truth in index:
            matrix[index[truth], index.get(pred, len(alphabet))] += 1
    return matrix


def top_pairs(matrix, alphabet=ALPHABET, k=10):
    labels = list(alphabet) + ["?"]
    pairs = [(int(matrix[i, j]), alphabet[i], labels[j])
             for i in range(len(alphabet)) for j in range(len(labels))
             if i != j and matrix[i, j]]
    return [f"{truth} read as {pred}: {count}"
            for count, truth, pred in sorted(pairs, reverse=True)[:k]]


def save_csv(path, matrix, alphabet=ALPHABET):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\read", *alphabet, "?"])
        for letter, row in zip(alphabet, matrix):
            writer.writerow([letter, *row.tolist()])


def heatmap(matrix, alphabet=ALPHABET, box=24, title=""):
    rows, cols = matrix.shape
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    colors = cv.applyColorMap(np.uint8(255 * np.sqrt(share)), cv.COLORMAP_VIRIDIS)
    image = np.full(((rows + 2) * box, (cols + 2) * box, 3), 255, np.uint8)
    labels = list(alphabet) + ["?"]
    for i in range(rows):
        for j in range(cols):
            y, x = (i + 2) * box, (j + 1) * box
            image[y:y + box - 1, x:x + box - 1] = colors[i, j] if matrix[i, j] else 235
            if matrix[i, j] and i != j:
                cv.putText(image, str(matrix[i, j]), (x + 2, y + box - 7),
                           cv.FONT_HERSHEY_SIMPLEX, .33, (255, 255, 255), 1)
    for i, label in enumerate(labels):
        if i < rows:
            cv.putText(image, label, (4, (i + 3) * box - 7), 0, .45, 0, 1)
        cv.putText(image, label, ((i + 1) * box + 6, 2 * box - 6), 0, .45, 0, 1)
    cv.putText(image, title + "  (row = true, column = read)", (4, box - 6), 0, .45, 0, 1)
    return image
