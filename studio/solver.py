"""One picture solved at once. The tracker needs several frames of a video, a picture is only one.

read_sheet() also runs in the reading process of the engine, so this file must not import Qt."""
import time

import cv2 as cv
import numpy as np

from ar_wordsearch.bent import centers
from ar_wordsearch.grid import detect, rect, transform
from ar_wordsearch.report import straighten
from ar_wordsearch.search import read_upright
from ar_wordsearch.tracker import LOST, READ, SEARCH, TRACK, Tracker


def read_sheet(straight, words, free_path):
    """Letters and words of a straight sheet: this takes most of the time. (result, milliseconds)"""
    started = time.perf_counter()
    result = read_upright(straight, words, free_path=free_path)
    return result, 1000 * (time.perf_counter() - started)


class Solved:
    """The result for one picture. Its attributes have the names of a Tracker, so the same code
    draws a picture and a video. now=False: the engine calls look() and take() by itself, and lets
    another process read the letters in between."""
    covered, img_pts, error, count = None, None, 0.0, None
    cell_px, tilt_deg = Tracker.cell_px, Tracker.tilt_deg

    def __init__(self, frame, words, free_path=False, now=True):
        self.words, self.free_path = words, free_path
        self.state, self.quad, self.bend, self.straight = READ, None, None, None
        self.rows = self.cols = self.turn = 0
        self.cells, self.matrix, self.hits = None, None, {}
        if now:
            self.look(frame)
            if self.quad is not None:
                self.take(read_sheet(self.straight, words, free_path)[0])

    def look(self, frame):
        """Find the grid. Without one, the state is SEARCH afterwards."""
        grid = detect(frame)
        if grid is None:
            self.state = SEARCH
            return
        self.rows, self.cols = grid.rows, grid.cols
        self.quad, self.bend, self.straight = straighten(grid)

    def take(self, result):
        """The letters and words have been read."""
        self.turn, _, _, self.cells, self.hits = result
        self.matrix = ["".join(cell[0][0] for cell in row) for row in self.cells]
        self.state = TRACK


def spots(tracker, quad=None):
    """The middle of every letter in the frame, in reading order: (rows, cols, 2) in px, or None
    while no paper is followed. quad: the smoothed corners, when the lines were drawn with them."""
    if tracker.quad is None or tracker.state in (SEARCH, LOST):
        return None
    rows, cols = tracker.rows, tracker.cols
    H = cv.getPerspectiveTransform(rect(rows, cols), np.float32(tracker.quad if quad is None else quad))
    places = transform(centers(rows, cols, tracker.bend), H).reshape(rows, cols, 2)
    return np.rot90(places, -(tracker.turn or 0))


def nearest_cell(places, x, y, reach=.75):
    """(row, column) of the letter under a point of the frame, or None when the point is more
    than `reach` cells away from every letter."""
    if places is None:
        return None
    distance = np.hypot(places[..., 0] - x, places[..., 1] - y)
    r, c = np.unravel_index(distance.argmin(), distance.shape)
    return (int(r), int(c)) if distance[r, c] < reach * cell_size(places, r, c) else None


def cell_size(places, r, c):
    """Distance from a letter to its neighbours, in px of the frame."""
    rows, cols = places.shape[:2]
    beside = places[r, c + 1 if c + 1 < cols else c - 1]
    below = places[r + 1 if r + 1 < rows else r - 1, c]
    return float((np.linalg.norm(beside - places[r, c]) + np.linalg.norm(below - places[r, c])) / 2)
