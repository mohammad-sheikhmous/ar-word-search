"""The way from the photo to the drawing, step by step, for the pipeline viewer ("lab").

    for step in Pipeline(frame, words).run(): ...

Every step calls the functions that the program really uses (grid.py, bent.py, sheet_reader.py,
search.py, overlay.py), measures their time, and draws pictures of what they saw. Nothing here is
a second version of the recognition; tests/test_studio.py checks that the last step gives the same
letters and words as the program itself.

    python -m studio.pipeline photo.jpg --words words.txt --out folder     (without a window)
"""
import argparse
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache

import cv2 as cv
import numpy as np

from ar_wordsearch import arabic, bent, grid as g, sheet_reader
from ar_wordsearch.overlay import INKS, THICK, Canvas, brackets, outline, project
from ar_wordsearch.preprocess import CELL, binarize, ink, letter_boxes, otsu, printed_lines
from ar_wordsearch.search import read_upright, rotate, search_sheet, unrotate
from ar_wordsearch.tracker import fit_lattice, lattice_quad

from .board import figure, letter_shape, mask_of
from .notes import Note, written

LARGE = 1200                                    # px: longest side of a picture of a step
BLUE, GREEN, RED, AMBER = (255, 176, 93), (138, 208, 79), (115, 127, 255), (31, 210, 255)      # BGR, see theme.HUES
WHITE, NIGHT, GREY, RULE = (255, 255, 255), (30, 25, 23), (150, 141, 134), (230, 226, 223)


@dataclass
class View:
    """One picture of a step. space: "photo", "grid" (as the grid was found) or "sheet" (the right
    way up): so a click can be turned into a cell. before: what the picture looked like before,
    same size, for the comparison. notes: numbers and short texts that are written over it."""
    name: str
    image: np.ndarray
    space: str = ""
    before: np.ndarray = None
    notes: list = field(default_factory=list)


@dataclass
class Step:
    name: str                                   # its texts are in texts.py under this name
    task: str                                   # T1 .. T5 of the course
    code: str                                   # where to find it
    lecture: str
    ms: float
    views: list
    facts: list = field(default_factory=list)   # (name of the text, value)
    status: str = "ok"                          # "ok", "warn" or "fail"


# ---------- drawing ----------
def colour(gray):
    return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)                                   # [L1 · cell 8]


def fit_size(picture, longest=LARGE):
    """(the picture, not larger than `longest` px, scale)"""
    s = min(1.0, longest / max(picture.shape[:2]))
    return (picture if s == 1 else cv.resize(picture, None, fx=s, fy=s, interpolation=cv.INTER_AREA)), s


def dim(picture, alpha=.38):
    """The photo in dark grey: a background for coloured marks."""
    gray = picture if picture.ndim == 2 else cv.cvtColor(picture, cv.COLOR_BGR2GRAY)
    return colour(cv.convertScaleAbs(gray, alpha=alpha))


def mark(picture, point, color, size=6, thick=2):
    """A small cross."""
    x, y = (int(round(float(v))) for v in point)
    cv.line(picture, (x - size, y), (x + size, y), color, thick, cv.LINE_AA)
    cv.line(picture, (x, y - size), (x, y + size), color, thick, cv.LINE_AA)


def polygon(picture, points, color, thick=2, fill=0.0):
    points = np.int32(np.round(points)).reshape(-1, 1, 2)
    if fill:
        layer = picture.copy()
        cv.fillPoly(layer, [points], color)
        cv.addWeighted(layer, fill, picture, 1 - fill, 0, dst=picture)           # [L6 · cell 99-102]
    cv.polylines(picture, [points], True, color, thick, cv.LINE_AA)


def grid_lines(picture, corners, color, thick=1):
    """Lines through all cell corners: corners has the shape (rows + 1, cols + 1, 2)."""
    points = np.int32(np.round(corners))
    for line in (*points, *points.swapaxes(0, 1)):
        cv.polylines(picture, [np.ascontiguousarray(line)], False, color, thick, cv.LINE_AA)


def shares(cell):
    """The candidates [(letter, score)] of a cell with scores from 0 to 1. For O, Q and D the reader
    adds half of a second score, the one for the shape (letters.read_sheet): then the sum is a mean here."""
    whole = 1.5 if cell[0][1] > 1 else 1.0
    return [(letter, score / whole) for letter, score in cell]


@lru_cache(maxsize=128)
def letter_mask(letter):
    """A letter in white on a black cell, the same shape as in the machine view."""
    return mask_of(letter_shape(letter, .62 * CELL, 0, 0), CELL, CELL)


def letter_board(letters, fills=None):
    """The letters printed in cells of CELL px. fills: (rows, cols, 3) colours."""
    rows, cols = len(letters), len(letters[0])
    board = np.full((rows * CELL, cols * CELL, 3), WHITE, np.uint8)
    if fills is not None:
        board = cv.resize(np.uint8(fills), (cols * CELL, rows * CELL), interpolation=cv.INTER_NEAREST)
    for k in range(rows + 1):
        cv.line(board, (0, k * CELL), (cols * CELL, k * CELL), RULE, 1)
    for k in range(cols + 1):
        cv.line(board, (k * CELL, 0), (k * CELL, rows * CELL), RULE, 1)
    for r, c in np.ndindex(rows, cols):
        if letters[r][c] != "?":
            shape, part = letter_mask(letters[r][c])[..., None] / 255., board[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            part[:] = part * (1 - shape) + np.float32(NIGHT) * shape
    return board


def shade(values):
    """Colours for numbers from 0 (paper) to 1 (strong orange): one hue, darker means more."""
    v = np.clip(np.asarray(values, float), 0, 1)[..., None]
    return np.float32(WHITE) * (1 - v) + np.float32((46, 150, 255)) * v


def checkers(height, width, size=12):
    """The usual background for transparent pictures."""
    y, x = np.mgrid[0:height, 0:width] // size
    return colour(np.uint8(np.where((x + y) % 2, 244, 226)))


# ---------- the steps ----------
class Pipeline:
    """Solves one frame and remembers everything on the way: grid, quad, bend, straight, turn,
    cells, hits. live: what the tracker knew when the frame was taken (engine.py), or None."""

    def __init__(self, frame, words, free_path=False, live=None):
        self.frame, self.words, self.free_path, self.live = frame, words, free_path, live
        self.photo, self.s = fit_size(frame)
        self.grid = self.quad = self.bend = self.straight = self.cells = None
        self.turn, self.hits, self.steps, self._ms = 0, {}, [], 0.0
        self.arabic = arabic.is_arabic(words)

    def time(self, function, *args, **options):
        """Call a function of the program; its time counts for the step that comes next."""
        start = time.perf_counter()
        out = function(*args, **options)
        self._ms += 1000 * (time.perf_counter() - start)
        return out

    def step(self, name, task, code, lecture, views, facts=(), status="ok"):
        step = Step(name, task, code, lecture, self._ms, views, list(facts), status)
        self._ms = 0.0
        self.steps.append(step)
        return step

    @property
    def total(self):
        return sum(step.ms for step in self.steps)

    def run(self):
        """Yields the steps in order. It stops after the search for the grid if there is none."""
        yield self.look()
        yield self.make_gray()
        yield self.find_ink()
        yield self.find_quads()
        yield self.test_quads()
        if self.grid is not None:
            yield self.sharpen_corners()
        else:
            yield self.find_letters()
            yield self.grow_mesh()
        if self.grid is None:
            return
        yield self.fit()
        yield self.straighten()
        yield self.separate_letters()
        yield self.cut_cells()
        yield self.choose_turn()
        yield self.match()
        yield self.search()
        if self.live:
            yield self.track()
        yield self.draw_layer()
        yield self.project()

    # ---------- T1 ----------
    def look(self):
        h, w = self.frame.shape[:2]
        gray = cv.cvtColor(self.photo, cv.COLOR_BGR2GRAY)
        return self.step("input", "T1", "video.py · Source.read", "L7 · 20", [View("photo", self.photo)], [
            ("size", f"{w} × {h}"), ("numbers", f"{w * h * 3:,}"),
            ("brightness", f"{gray.mean():.0f}/255"), ("contrast", f"{gray.std():.0f}")])

    def make_gray(self):
        self.gray, self.small, self.scale = self.time(g.shrink, self.frame)
        h, w = self.small.shape
        return self.step("gray", "T1", "grid.py · shrink", "L1 · 8, 18",
                         [View("small", colour(self.small)),
                          View("full", colour(fit_size(self.gray)[0]), before=self.photo)],
                         [("small_size", f"{w} × {h}"), ("scale", f"{self.scale:.2f}"),
                          ("pixels_left", f"{100 * self.small.size / self.gray.size:.0f} %")])

    def find_ink(self):
        self.mask = self.time(g.frame_ink, self.small)
        others = otsu(self.small), binarize(self.small)
        before = colour(self.small)
        share = [f"{100 * np.mean(m > 0):.1f} %" for m in (self.mask, *others)]
        return self.step("ink", "T1", "preprocess.py · ratio_ink", "L7 · 4, 9", [
            View("ratio", colour(self.mask), before=before), View("otsu", colour(others[0]), before=before),
            View("adaptive", colour(others[1]), before=before)],
            [("rule", "< 92 %"), ("ink_ratio", share[0]), ("ink_otsu", share[1]), ("ink_adaptive", share[2])])

    # ---------- T2 ----------
    def find_quads(self):
        self.contours, self.quads = self.time(g.quadrilaterals, self.mask)
        k = self.photo.shape[1] / self.small.shape[1]
        thick = max(1, round(self.photo.shape[1] / 700))
        lines, shapes = dim(self.photo), dim(self.photo, .55)
        for i, contour in enumerate(self.contours):
            cv.polylines(lines, [np.int32(contour * k)], True, INKS[i % len(INKS)], thick, cv.LINE_AA)
        for i, quad in enumerate(reversed(self.quads)):                        # the large ones first
            polygon(shapes, quad * k, INKS[(len(self.quads) - 1 - i) % len(INKS)], thick + 1, .16)
        # every number at another corner: the inner and the outer edge of a frame lie together
        notes = [Note(str(i + 1), *(g.order_corners(np.float32(quad.reshape(4, 2)))[i % 4] * k), INKS[i % len(INKS)])
                 for i, quad in enumerate(self.quads)]
        return self.step("quads", "T2", "grid.py · quadrilaterals", "L5 · 26",
                         [View("candidates", shapes, notes=notes), View("contours", lines)],
                         [("contours", f"{len(self.contours):,}"), ("quads", str(len(self.quads)))],
                         "ok" if self.quads else "warn")

    def test_quads(self):
        """Every candidate gets the test of analyse(); the one with most cells wins."""
        views, best, number = [], None, 0
        exact = [self.time(g.exact_corners, self.gray, quad, self.scale) for quad in self.quads]
        self.corners_ms, self._ms = self._ms, 0.0                 # shown with the next step
        for i, (rough, corners) in enumerate(exact):
            grid = self.time(g.analyse, self.gray, corners)
            if grid and (best is None or grid.rows * grid.cols > best.rows * best.cols):
                best, number, self.rough = grid, i, rough
            views.append((i, corners, grid))
        self.grid = best
        # the winner first, then the four largest of the others
        views.sort(key=lambda v: (v[0] != number or best is None, -v[0]))
        pictures = [self.profiles(f"#{i + 1}", corners, grid)
                    for i, corners, grid in views[:1] + sorted(views[1:5], key=lambda v: v[0])]
        facts = [("tested", str(len(self.quads))), ("passed", str(sum(v[2] is not None for v in views)))]
        if best:
            facts += [("winner", f"#{number + 1}"), ("grid_size", f"{best.rows} × {best.cols}")]
        return self.step("lattice", "T2", "grid.py · analyse, lattice", "",
                         pictures or [View("photo", dim(self.photo))], facts, "ok" if best else "warn")

    def profiles(self, name, corners, grid):
        """The test picture of a candidate, with the ink of every column under it and the ink of
        every row beside it. The number of their peaks is written in the corner between both."""
        _, letters, _ = g.letter_ink(self.gray, corners)
        side, room, large = letters.shape[0], 130, 1.6
        out = np.full((side + room, side + room, 3), NIGHT, np.uint8)
        out[:side, :side] = np.maximum(colour(letters), np.uint8(NIGHT))
        tone, counts = GREEN if grid else RED, []
        for axis in (0, 1):                                     # 0: columns, 1: rows
            profile = letters.sum(axis=axis, dtype=float)
            bars = np.int32(np.round((room - 34) * profile / max(profile.max(), 1)))
            found = g.lattice(profile)
            for i, n in enumerate(bars):
                a, b = ((i, side + 10), (i, side + 10 + n)) if axis == 0 else ((side + 10, i), (side + 10 + n, i))
                cv.line(out, a, b, BLUE, 1)
            for middle in found[1] + found[2] * np.arange(found[0]) if found else ():
                i = int(round(middle))
                a, b = ((i, 0), (i, side + 8)) if axis == 0 else ((0, i), (side + 8, i))
                cv.line(out, a, b, GREEN, 1, cv.LINE_AA)
            counts.append(str(found[0]) if found else "?")
        cv.rectangle(out, (0, 0), (side, side), tone, 2)
        middle = large * (side + room / 2)
        return View(name, cv.resize(out, None, fx=large, fy=large, interpolation=cv.INTER_LINEAR),
                    notes=[Note(f"{counts[1]} × {counts[0]}", middle, middle, tone)])

    def sharpen_corners(self):
        self._ms = self.corners_ms
        exact, reach, zoom = self.grid.corners, 18, 11
        tiles = []
        for i, (before, after) in enumerate(zip(self.rough, exact)):
            x0, y0 = (int(round(float(v))) - reach for v in before)
            around = cv.copyMakeBorder(self.gray, 60, 60, 60, 60, cv.BORDER_REPLICATE)
            patch = around[y0 + 60:y0 + 61 + 2 * reach, x0 + 60:x0 + 61 + 2 * reach]
            patch = cv.normalize(patch, None, 20, 240, cv.NORM_MINMAX)             # for the eye only
            tile = colour(cv.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv.INTER_NEAREST))
            a, b = ((p - (x0, y0) + .5) * zoom for p in (before, after))
            cv.line(tile, tuple(np.int32(a)), tuple(np.int32(b)), WHITE, 1, cv.LINE_AA)
            mark(tile, a, AMBER, 13, 3)
            mark(tile, b, GREEN, 13, 3)
            tiles.append(cv.copyMakeBorder(tile, 6, 6, 6, 6, cv.BORDER_CONSTANT, value=NIGHT))
        (tl, tr, br, bl), size = tiles, tiles[0].shape[0]
        photo = dim(self.photo, .6)
        polygon(photo, exact * self.s, GREEN, max(2, round(photo.shape[1] / 500)))
        shift = np.linalg.norm(exact - self.rough, axis=1)
        return self.step("corners", "T2", "grid.py · exact_corners", "",
                         [View("zoomed", np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]), notes=[
                             Note(str(i + 1), (x + 1) * size - 44, y * size + 44, AMBER)
                             for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]),
                          View("on_photo", photo, notes=[Note(str(i + 1), *(point * self.s), AMBER)
                                                         for i, point in enumerate(exact)])],
                         [("shift_mean", f"{shift.mean():.2f} px"), ("shift_max", f"{shift.max():.2f} px")])

    # ---------- T2 on bent paper: no quadrilateral passed ----------
    def find_letters(self):
        points, _, mask = self.time(bent.letter_points, self.gray)
        self.points_ms = self._ms
        photo, radius = dim(self.photo, .5), max(2, round(self.photo.shape[1] / 330))
        for x, y in points * self.s:
            cv.circle(photo, (int(x), int(y)), radius, AMBER, -1, cv.LINE_AA)
        return self.step("letters", "T2", "bent.py · letter_points", "",
                         [View("points", photo), View("ratio", colour(fit_size(mask)[0]))],
                         [("points", f"{len(points):,}"), ("needed", f"≥ {bent.MIN_LETTERS}")],
                         "ok" if len(points) >= bent.MIN_LETTERS else "fail")

    def grow_mesh(self):
        self.grid = self.time(g.detect_bent, self.gray)
        self._ms = max(0.0, self._ms - self.points_ms)            # letter_points runs again inside
        photo, thick = dim(self.photo, .55), max(1, round(self.photo.shape[1] / 600))
        if self.grid is None:
            return self.step("mesh", "T2", "bent.py · grow, fit_mesh", "", [View("on_photo", photo)],
                             [("grid_size", "—")], "fail")
        mesh, n = self.grid.mesh, bent.NODES
        nodes = mesh.nodes() * self.s
        for line in nodes[n // 2::n]:
            cv.polylines(photo, [np.int32(line)], False, BLUE, thick, cv.LINE_AA)
        for line in nodes[:, n // 2::n].swapaxes(0, 1):
            cv.polylines(photo, [np.int32(line)], False, AMBER, thick, cv.LINE_AA)
        for x, y in nodes[n // 2::n, n // 2::n].reshape(-1, 2):
            cv.circle(photo, (int(x), int(y)), 2 * thick + 1, WHITE, -1, cv.LINE_AA)
        polygon(photo, np.concatenate([nodes[0], nodes[1:, -1], nodes[-1, -2::-1], nodes[-2:0:-1, 0]]),
                GREEN, thick + 1)
        return self.step("mesh", "T2", "bent.py · grow, fit_mesh", "", [View("on_photo", photo, "photo")],
                         [("grid_size", f"{mesh.rows} × {mesh.cols}"), ("degree", str(bent.DEGREE)),
                          ("coefficients", str(mesh.coef.size))])

    # ---------- from the frame to the letters ----------
    def fit(self):
        rows, cols = self.grid.rows, self.grid.cols
        start = lattice_quad(self.grid)
        self.quad, self.bend = self.time(fit_lattice, self.grid, self.gray)
        (first, d0), (last, d1) = (self.offsets(q, b) for q, b in ((start, None), (self.quad, self.bend)))
        facts = [("offset_before", f"{d0:.2f} px"), ("offset_after", f"{d1:.2f} px")]
        if self.bend is not None:
            shift = np.linalg.norm(self.bend - bent.surface_points(rows, cols)[:, ::-1].reshape(
                self.bend.shape) * CELL, axis=2)
            facts.append(("bend", f"{shift.max():.0f} px"))
        else:
            facts.append(("bend", "0"))
        return self.step("fit", "T2", "tracker.py · fit_lattice", "L6 · 86",
                         [View("after", last, "grid", before=first), View("before", first, "grid")], facts)

    def offsets(self, quad, bend):
        """How far is every letter from the middle of its cell? The arrows are 3 times too long."""
        straight = g.warp(self.gray, quad, self.grid.rows, self.grid.cols, CELL, bend)
        has, box = letter_boxes(ink(straight))
        out = cv.addWeighted(colour(straight), .45, np.full_like(colour(straight), 255), .55, 0)
        grid_lines(out, bent.cell_corners(self.grid.rows, self.grid.cols), RULE)
        distances = []
        for r, c in np.argwhere(has):
            middle = np.float32([(c + .5) * CELL, (r + .5) * CELL])
            letter = (box[r, c, :2] + box[r, c, 2:] - 1) / 2
            distances.append(float(np.linalg.norm(letter - middle)))
            tip = middle + 3 * (letter - middle)
            tone = np.float32(GREEN) * (1 - min(1, distances[-1] / 6)) + np.float32(RED) * min(1, distances[-1] / 6)
            tone = tuple(float(v) for v in tone)
            cv.line(out, tuple(np.int32(middle)), tuple(np.int32(tip)), tone, 3, cv.LINE_AA)
            cv.circle(out, tuple(np.int32(tip)), 4, tone, -1, cv.LINE_AA)
        return out, float(np.mean(distances)) if distances else 0.0

    def straighten(self):
        rows, cols = self.grid.rows, self.grid.cols
        self.straight = self.time(g.warp, self.gray, self.quad, rows, cols, CELL, self.bend, cv.INTER_CUBIC)
        H = g.square_warp(self.quad, cols * CELL, rows * CELL)
        photo, thick = self.photo.copy(), max(1, round(self.photo.shape[1] / 800))
        back = np.linalg.inv(H)
        corners = bent.cell_corners(rows, cols, self.bend)
        places = g.transform(corners, back).reshape(corners.shape) * self.s
        grid_lines(photo, places, BLUE, thick)
        polygon(photo, g.transform(outline(rows, cols, self.bend), back) * self.s, GREEN, thick + 1)
        side = np.linalg.norm(self.quad - np.roll(self.quad, -1, axis=0), axis=1)
        w, h = side[[0, 2]].mean() / cols, side[[1, 3]].mean() / rows
        matrix = "\n".join("  ".join(f"{v:.4f}" if v == 0 or abs(v) >= .001 else f"{v:.1e}" for v in row)
                           for row in H / H[2, 2])
        return self.step("straight", "T2", "grid.py · warp", "L2/3 · 12",
                         [View("straightened", colour(self.straight), "grid"), View("cells_on_photo", photo, "photo")],
                         [("cell_px", f"{min(w, h):.0f} px"),
                          ("tilt", f"{np.degrees(np.arccos(min(w, h) / max(w, h))):.0f}°"), ("matrix", matrix)])

    # ---------- T3 ----------
    def separate_letters(self):
        dark = self.time(ink, self.straight)
        has, box = self.time(letter_boxes, dark)
        lines = self.time(printed_lines, dark)
        self.boxes_ms = self._ms
        boxes = colour(self.straight)
        for x0, y0, x1, y1 in np.int32(box[has]):
            cv.rectangle(boxes, (x0 - 1, y0 - 1), (x1, y1), GREEN, 2, cv.LINE_AA)
        if lines is not None:
            boxes[lines > 0] = RED
        return self.step("boxes", "T3", "preprocess.py · ink, letter_boxes", "",
                         [View("boxes", boxes, "grid", before=colour(self.straight)),
                          View("darkness", colour(np.uint8(255 * dark)), "grid", before=colour(self.straight))],
                         [("letters", f"{int(has.sum())}/{has.size}"),
                          ("lines", "—" if lines is None else f"{100 * np.mean(lines > 0):.1f} %")],
                         "ok" if has.mean() > .95 else "warn")

    def cut_cells(self):
        pictures = self.time(sheet_reader.cell_pictures, self.straight)
        self.pictures_ms = self._ms
        self._ms = max(0.0, self._ms - self.boxes_ms)             # it separates the letters again
        rows, cols, n = self.grid.rows, self.grid.cols, sheet_reader.SIZE
        vectors = pictures[:, pictures.shape[1] // 2].reshape(rows, cols, n, n)
        # stretch every vector to 0..255 for the eye, and leave a gap between the cells
        low, high = vectors.min(axis=(2, 3), keepdims=True), vectors.max(axis=(2, 3), keepdims=True)
        tiles = np.pad(255 * (vectors - low) / np.maximum(high - low, 1e-6), ((0, 0), (0, 0), (2, 2), (2, 2)),
                       constant_values=60)
        sheet = np.uint8(tiles.swapaxes(1, 2).reshape(rows * (n + 4), cols * (n + 4)))
        sheet = cv.resize(sheet, (cols * CELL, rows * CELL), interpolation=cv.INTER_LINEAR)
        return self.step("cells", "T3", "sheet_reader.py · cell_pictures", "",
                         [View("vectors", colour(sheet), "grid", before=colour(self.straight))],
                         [("cells", str(rows * cols)), ("vector", f"{n} × {n} = {n * n}"),
                          ("shifts", str(pictures.shape[1]))])

    def choose_turn(self):
        """read_upright reads the letters AND searches the words, once for every rotation that it
        tries. Here its time is divided between this step, match() and search()."""
        self.tries = []
        self.turn, _, _, self.cells, self.hits = self.time(
            read_upright, self.straight, self.words, None, self.free_path, self.tries)
        all_ms, self._ms = self._ms, 0.0
        self.time(search_sheet, self.cells, self.words, self.free_path)
        self.search_ms = self._ms
        self.read_ms = max(0.0, all_ms / len(self.tries) - self.search_ms)
        self._ms = max(0.0, all_ms - self.read_ms - self.search_ms)
        self.matrix = ["".join(cell[0][0] for cell in row) for row in self.cells]
        tried = {k: count for k, count, _, _ in self.tries}
        tiles, notes, side, below = [], [], 330, 46
        for k in range(4):
            sheet = rotate(self.straight, k)
            s = (side - 40) / max(sheet.shape)
            small = colour(cv.resize(sheet, None, fx=s, fy=s, interpolation=cv.INTER_AREA))
            tone = GREEN if k == self.turn else BLUE if k in tried else GREY
            small = small if k in tried else cv.convertScaleAbs(small, alpha=.45)
            tile = np.full((side + below, side, 3), NIGHT, np.uint8)
            y, x = 20, (side - small.shape[1]) // 2
            tile[y:y + small.shape[0], x:x + small.shape[1]] = small
            cv.rectangle(tile, (x - 4, y - 4), (x + small.shape[1] + 3, y + small.shape[0] + 3), tone, 3, cv.LINE_AA)
            text = f"{90 * k}°" + (f"  {tried[k]}/{len(self.words)}" if k in tried else "")
            notes.append(Note(text, side * (k % 2 + .5), (side + below) * (k // 2) + side + 16, tone))
            tiles.append(tile)
        return self.step("turn", "T3", "search.py · read_upright", "L1 · 24",
                         [View("rotations", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), notes=notes)],
                         [("turn", f"{90 * self.turn}°"), ("rotations_read", str(len(self.tries))),
                          ("words_there", f"{tried[self.turn]}/{len(self.words)}")])

    def match(self):
        self._ms = max(0.0, self.read_ms - self.pictures_ms)      # that part was the step before
        letters = [[cell[0][0] for cell in row] for row in self.cells]
        best, second = (np.array([[cell[i][1] for cell in row] for row in self.cells]) for i in (0, 1))
        gap = best - second
        self.doubtful = gap < .02
        views = [View("confidence", letter_board(letters, shade(1 - gap / .12)), "sheet"),
                 View("read_letters", letter_board(letters), "sheet",
                      before=colour(rotate(self.straight, self.turn)))]
        mean = np.mean([shares(cell)[0][1] for row in self.cells for cell in row])
        facts = [("mean_score", f"{mean:.3f}"), ("doubtful", f"{int(self.doubtful.sum())}/{gap.size}")]
        if self.arabic:
            facts.insert(0, ("templates", "504 × 4"))
        else:
            upright = rotate(self.straight, self.turn)
            self.styles = sheet_reader.choose_styles(sheet_reader.cell_pictures(upright))
            names = sheet_reader.glyphs()[0]
            font, size, blur = self.styles[0]
            facts = [("styles", str(len(names) * len(sheet_reader.SIZES) * len(sheet_reader.BLURS))),
                     ("best_style", f"{os.path.splitext(names[font])[0]} · {size:g} · σ {blur:g}")] + facts
        return self.step("match_arabic" if self.arabic else "match", "T3",
                         "arabic.py · read_sheet" if self.arabic else "sheet_reader.py · read", "L6 · 72",
                         views, facts, "warn" if (best <= 0).any() else "ok")

    def search(self):
        self._ms = self.search_ms
        rows, cols = len(self.cells), len(self.cells[0])
        canvas = self.ink_canvas()
        canvas.update(rows, cols, 0, self.hits, self.words, None, self.free_path)
        board = letter_board(self.matrix)
        lines = board.copy()
        project(lines, canvas, g.rect(rows, cols), rows, cols)
        found = [w for w in self.words if self.hits[w]]
        doubt = [w for w in found if self.hits[w][0][1]]
        facts = [("found", f"{len(found)}/{len(self.words)}")]
        if doubt:
            facts.append(("with_doubt", " ، ".join(doubt) if self.arabic else ", ".join(doubt)))
        missing = [w for w in self.words if not self.hits[w]]
        if missing:
            facts.append(("missing", " ، ".join(missing) if self.arabic else ", ".join(missing)))
        return self.step("free_path" if self.free_path else "search", "T3",
                         "free_path.py · find_all_paths" if self.free_path else "search.py · search_every", "",
                         [View("words", lines, "sheet", before=board)], facts, "ok" if found else "warn")

    # ---------- T4: only for a frame of a video or a camera ----------
    def track(self):
        live, photo = self.live, dim(self.photo, .6)
        self._ms = live["ms"]
        thick = max(1, round(photo.shape[1] / 700))
        polygon(photo, live["quad"] * self.s, GREEN, thick + 1)
        for x, y in live["points"] * self.s:
            cv.circle(photo, (int(x), int(y)), 2 * thick + 1, AMBER, -1, cv.LINE_AA)
        views = [View("flow_points", photo)]
        if live["votes"].size == len(self.cells) * len(self.cells[0]):
            votes = live["votes"]
            views.append(View("votes", letter_board(self.matrix, shade(1 - votes / live["most"])), "sheet"))
        return self.step("track", "T4", "tracker.py · Tracker.update", "L6 · 86", views, [
            ("flow_points", str(len(live["points"]))), ("error", f"{live['error']:.2f} px"),
            ("votes", f"{live['votes'].min():.0f}–{live['votes'].max():.0f}/{live['most']}"),
            ("detections", f"{live['detections']:.1f} %")])

    # ---------- T5 ----------
    @staticmethod
    def ink_canvas():
        """The same lines as under Solve."""
        canvas = Canvas(ink=True)
        canvas.figure = figure
        return canvas

    def draw_layer(self):
        rows, cols = self.grid.rows, self.grid.cols
        self.canvas = self.ink_canvas()
        self.time(self.canvas.update, rows, cols, self.turn, self.hits, self.words, self.bend, self.free_path)
        layer = self.canvas.layer
        there = layer[..., 3:] / 255.                              # where there is ink; without ink all light passes
        view = np.uint8(checkers(*layer.shape[:2]) * (1 - there) + 255 * there - layer[..., :3])
        return self.step("layer", "T5", "overlay.py · Canvas.update", "L6 · 99",
                         [View("layer", view), View("ink_mask", colour(layer[..., 3]))],
                         [("layer_size", f"{layer.shape[1]} × {layer.shape[0]} × 4"),
                          ("strokes", str(sum(len(found) for found in self.hits.values()))), ("line_width", f"{THICK:g}")])

    def project(self):
        rows, cols = self.grid.rows, self.grid.cols
        self.time(project, self.frame.copy(), self.canvas, self.quad, rows, cols)       # the real size
        ms, self._ms = self._ms, 0.0
        result = self.photo.copy()
        there = project(result, self.canvas, self.quad * self.s, rows, cols)
        brackets(result, self.quad * self.s, rows, cols, self.bend, GREEN)
        flat = np.full_like(result, 255)
        project(flat, self.canvas, self.quad * self.s, rows, cols)
        self.result, self._ms = result, ms
        found = sum(bool(h) for h in self.hits.values())
        step = self.step("project", "T5", "overlay.py · project", "L6 · 99",
                         [View("result", result, "photo", before=self.photo), View("projected", flat, "photo")],
                         [("found", f"{found}/{len(self.words)}"),
                          ("covered_area", f"{100 * np.mean(there > 0) if there is not None else 0:.1f} %")],
                         "ok" if found else "warn")
        step.facts.append(("total", f"{self.total:.0f} ms"))
        return step

    # ---------- one cell, for the inspector ----------
    def cell_at(self, view, x, y):
        """(row, column) in reading order for a point of a picture, or None."""
        if self.cells is None or not view.space:
            return None
        if view.space == "photo":
            H = g.square_warp(self.quad, self.grid.cols * CELL, self.grid.rows * CELL)
            places = bent.centers(self.grid.rows, self.grid.cols, self.bend)
            point = g.transform([[x / self.s, y / self.s]], H)[0]
            distance = np.linalg.norm(places - point, axis=2)
            r, c = np.unravel_index(distance.argmin(), distance.shape)
            if distance[r, c] > .8 * CELL:
                return None
        else:
            r, c = int(y // CELL), int(x // CELL)
        rows, cols = len(self.cells), len(self.cells[0])
        if view.space == "sheet":
            return (r, c) if 0 <= r < rows and 0 <= c < cols else None
        return next((cell for cell in np.ndindex(rows, cols)
                     if unrotate(*cell, self.turn, self.grid.rows, self.grid.cols) == (r, c)), None)

    def place_in(self, view, r, c):
        """The four corners of a cell in a picture (for the frame around the chosen cell)."""
        if view.space == "sheet":
            return g.rect(1, 1) + np.float32([c * CELL, r * CELL])
        r, c = unrotate(r, c, self.turn, self.grid.rows, self.grid.cols)
        if view.space == "grid":
            return g.rect(1, 1) + np.float32([c * CELL, r * CELL])
        p = bent.cell_corners(self.grid.rows, self.grid.cols, self.bend)
        back = np.linalg.inv(g.square_warp(self.quad, self.grid.cols * CELL, self.grid.rows * CELL))
        return g.transform([p[r, c], p[r, c + 1], p[r + 1, c + 1], p[r + 1, c]], back) * self.s

    def inspect(self, r, c):
        """Everything about one cell: its picture, the best letters, its place, its neighbours."""
        upright = rotate(self.straight, self.turn)
        picture = upright[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        rows, cols = len(self.cells), len(self.cells[0])
        r0, c0 = unrotate(r, c, self.turn, self.grid.rows, self.grid.cols)
        middle = bent.centers(self.grid.rows, self.grid.cols, self.bend)[r0, c0]
        back = np.linalg.inv(g.square_warp(self.quad, self.grid.cols * CELL, self.grid.rows * CELL))
        around = [[self.matrix[y][x] if 0 <= y < rows and 0 <= x < cols else "" for x in (c - 1, c, c + 1)]
                  for y in (r - 1, r, r + 1)]
        return dict(row=r + 1, col=c + 1, picture=colour(picture), best=shares(self.cells[r][c]), around=around,
                    place=g.transform([middle], back)[0], parts=self.parts_of(picture, self.matrix[r][c]),
                    words=[w for w in self.words if any((r, c) in path for path, _ in self.hits.get(w, []))])

    def parts_of(self, picture, letter):
        """What the reader compares. Arabic: the body (blue) and the dots (orange) of the letter.
        English: the template of the letter in the style of this sheet."""
        out = np.full((CELL, CELL, 3), NIGHT, np.uint8)
        if letter == "?":
            return out
        if self.arabic:
            parts = arabic.segment(picture)
            if parts is not None:
                body, full = (cv.resize(p, (CELL, CELL), interpolation=cv.INTER_AREA) for p in parts[::2])
                out[full > 100], out[body > 100] = AMBER, BLUE
            return out
        template = sheet_reader.templates(*self.styles[0])[ord(letter) - 65].reshape(sheet_reader.SIZE, -1)
        template = 255 * (template - template.min()) / max(float(np.ptp(template)), 1e-6)
        return colour(cv.resize(np.uint8(template), (CELL, CELL), interpolation=cv.INTER_LINEAR))


def main():
    from PySide6.QtGui import QGuiApplication
    from ar_wordsearch.search import load_words
    from . import theme
    from .media import read_picture, write_picture
    ap = argparse.ArgumentParser(prog="studio.pipeline")
    ap.add_argument("picture")
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--free-path", action="store_true")
    ap.add_argument("--out", default="pipeline_steps")
    args = ap.parse_args()
    picture = read_picture(args.picture)
    if picture is None:
        ap.error(f"cannot read the picture {args.picture}")
    os.makedirs(args.out, exist_ok=True)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")          # only for the letters in the pictures
    application = QGuiApplication([])
    theme.load_fonts()
    pipeline = Pipeline(picture, load_words(args.words), args.free_path)
    for i, step in enumerate(pipeline.run(), start=1):
        print(f"{i:2d} {step.task} {step.name:12s} {step.ms:7.1f} ms  {step.status:4s}", *step.facts)
        for view in step.views:
            write_picture(os.path.join(args.out, f"{i:02d}_{step.name}_{view.name.strip('#')}.png"),
                          written(view.image, view.notes))
    print(f"total {pipeline.total:.0f} ms, pictures in {args.out}")
    application.quit()


if __name__ == "__main__":
    main()
