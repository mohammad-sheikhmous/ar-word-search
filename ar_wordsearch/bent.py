"""T2/T4: bent paper.

grid.detect looks for a frame with four straight sides and maps it to a square with ONE
homography. That is exact only when the paper is flat. A sheet held in the hand bends: its
frame is no longer a quadrilateral, so no grid was found at all (English2.mp4 from frame
1001 on), and one homography would put letters into the wrong cells.

The idea uses classical steps only (not in lectures, except where marked):
  1. letters = connected components of the thresholded picture, one point per letter;
  2. grow a lattice from a letter in the middle: from every letter step to the nearest letter
     on its right, left, top and bottom. Every step is corrected by the letter it finds, so
     the lattice follows the bend;
  3. fit a smooth surface through all letters (least squares): x and y in the image are
     polynomials of (row, column). It replaces the homography.
"""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

from .preprocess import CELL, ink, letter_boxes, ratio_ink

DEGREE = 4             # of the polynomials: follows a sheet with a bent corner too (3 did not)
NODES = 4              # surface points per cell side when a picture is straightened
MIN_LETTERS = 60       # an 8x8 grid has 64 letters
FLAT = 1 / 24          # letters less than this from their places (in cells): the paper is flat


def terms(rc):
    """The terms r^i * c^j (i + j <= DEGREE) of the polynomial, one line per (row, column)."""
    r, c = np.asarray(rc, float).reshape(-1, 2).T / 16 - .5       # small numbers: a stable fit
    return np.stack([r ** i * c ** j for i in range(DEGREE + 1) for j in range(DEGREE + 1 - i)], 1)


def fit_surface(rc, values, tolerance):
    """Least squares in 3 rounds. Each round leaves out the points that lie further from the
    surface than 3 times the median, but never points closer than `tolerance`.
    Returns (coefficients, distance of every point from the surface)."""
    A, keep = terms(rc), np.ones(len(values), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], values[keep], rcond=None)[0]
        distance = np.linalg.norm(A @ coef - values, axis=1)
        keep = distance < max(3 * np.median(distance), tolerance)
    return coef, distance


@lru_cache(maxsize=8)
def surface_points(rows, cols):
    """(row, column) of all surface points: cell corners at whole numbers, centres at .5."""
    return np.mgrid[0:rows * NODES + 1, 0:cols * NODES + 1].reshape(2, -1).T / NODES


@lru_cache(maxsize=8)
def _pixels(rows, cols, cell):
    """x and y of every pixel of a straight grid picture, counted in surface points."""
    return np.meshgrid(np.arange(cols * cell, dtype=np.float32) * NODES / cell,
                       np.arange(rows * cell, dtype=np.float32) * NODES / cell)


def sample(picture, nodes, cell=CELL, flags=cv.INTER_LINEAR):
    """Straight grid picture with `cell` px per cell. nodes[i, j] = (x, y): the place in
    `picture` of lattice position (i / NODES, j / NODES). The places of the pixels between
    these points are a bilinear mix of the 4 points around them. flags: interpolation."""
    rows, cols = (n // NODES for n in nodes.shape[:2])
    x, y = _pixels(rows, cols, cell)
    place = [cv.remap(np.float32(nodes[..., i]), x, y, cv.INTER_LINEAR) for i in (0, 1)]
    return cv.remap(picture, *place, flags, borderMode=cv.BORDER_REPLICATE)


@dataclass
class Mesh:
    """The letter lattice of a bent sheet as a smooth surface in the image."""
    rows: int
    cols: int
    coef: np.ndarray

    def at(self, rc):
        """Image points of lattice positions (row, column)."""
        return np.float32(terms(rc) @ self.coef)

    def quad(self):
        """The 4 corners of the lattice in the image, clockwise."""
        return self.at([(0, 0), (0, self.cols), (self.rows, self.cols), (self.rows, 0)])

    def homography(self):
        """The best flat approximation: image -> square-cell grid, least squares over all cells."""
        places = np.argwhere(np.ones((self.rows, self.cols))) + .5
        return cv.findHomography(self.at(places), np.float32(places[:, ::-1] * CELL))[0]  # [L6 · cell 86]

    def nodes(self):
        """Image points of the whole surface, for sample()."""
        return self.at(surface_points(self.rows, self.cols)).reshape(
            self.rows * NODES + 1, self.cols * NODES + 1, 2)


# ---------- the bend of a grid that is already warped ----------
# `bend` = the surface points in the flat-warped grid (CELL px per cell), None for flat paper.

def mesh_bend(mesh, H):
    """Bend of a mesh in the flat grid that the homography H makes from the image, or None when
    the paper turns out to be flat (e.g. a flat sheet with a hidden frame corner)."""
    nodes = mesh.nodes()
    bend = cv.perspectiveTransform(nodes.reshape(-1, 1, 2), H)[:, 0]               # [L6 · cell 86]
    shift = bend - surface_points(mesh.rows, mesh.cols)[:, ::-1] * CELL
    return None if is_flat(shift) else bend.reshape(nodes.shape)


def is_flat(shift):
    """Are the surface points, on average, less than FLAT of a cell from their flat places?"""
    return np.sqrt((shift ** 2).sum(axis=1).mean()) < FLAT * CELL


def turn_bend(bend, k, cols):
    """Bend of the same grid when its corners are counted from corner k on: k quarter turns to
    the left. cols: columns before the turn."""
    rows = 0 if bend is None else bend.shape[0] // NODES
    for _ in range(k if bend is not None else 0):
        x, y = bend[..., 0], bend[..., 1]
        bend, rows, cols = np.rot90(np.dstack([y, cols * CELL - x])).copy(), cols, rows
    return bend


def measure(warped):
    """Bend of a warped grid, seen from its letters; None when the paper is flat.
    Every letter is printed in the middle of its cell, so its shift from there is the bend.
    One letter alone is not exact (J, L); a smooth surface through all shifts is."""
    rows, cols = warped.shape[0] // CELL, warped.shape[1] // CELL
    has, box = letter_boxes(ink(warped))
    if has.mean() < .7:
        return None
    place = (np.argwhere(has) + .5)
    middle = (box[has][:, :2] + box[has][:, 2:] - 1) / 2
    coef, _ = fit_surface(place, middle - place[:, ::-1] * CELL, .06 * CELL)
    points = surface_points(rows, cols)
    shift = terms(points) @ coef
    if is_flat(shift):
        return None
    return np.float32(points[:, ::-1] * CELL + shift).reshape(rows * NODES + 1, cols * NODES + 1, 2)


def centers(rows, cols, bend=None):
    """(rows, cols, 2): where the letters are in the flat-warped grid, in CELL px."""
    if bend is not None:
        return bend[NODES // 2::NODES, NODES // 2::NODES]
    c, r = np.meshgrid(np.arange(cols) + .5, np.arange(rows) + .5)
    return np.float32(np.dstack([c, r]) * CELL)


def cell_corners(rows, cols, bend=None):
    """(rows + 1, cols + 1, 2): the corners of all cells, like centers()."""
    if bend is not None:
        return bend[::NODES, ::NODES]
    c, r = np.meshgrid(np.arange(cols + 1), np.arange(rows + 1))
    return np.float32(np.dstack([c, r]) * CELL)


# ---------- finding a bent grid in the frame ----------
def letter_points(gray):
    """(middle, area) of every letter-sized piece of ink, and the ink mask."""
    mask = ratio_ink(gray, .12, 24)
    _, _, stats, middle = cv.connectedComponentsWithStats(mask)
    w, h, area = stats[:, 2], stats[:, 3], stats[:, 4]
    size = np.maximum(w, h)
    keep = (size >= 4) & (size <= 70) & (area >= 9) & (area > .1 * w * h)
    keep[0] = False                                                # background
    return middle[keep], area[keep], mask


def closed_regions(mask, points):
    """Letters inside each closed dark line (the printed frame), smallest region first. The
    whole picture comes last: it is used when the frame is broken or hidden."""
    small = cv.resize(mask, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    contours, _ = cv.findContours(np.uint8(small > 60), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)  # [L5 · cell 26]
    x, y = np.int32(points.T / 2)
    regions = []
    for contour in sorted(contours, key=cv.contourArea):
        if cv.contourArea(contour) < .012 * small.size:
            continue
        region = np.zeros(small.shape, np.uint8)
        cv.fillPoly(region, [contour], 1)
        inside = region[np.minimum(y, small.shape[0] - 1), np.minimum(x, small.shape[1] - 1)] > 0
        if inside.sum() >= MIN_LETTERS:
            regions.append(inside)
    return regions[:4] + [np.ones(len(points), bool)]


def first_steps(points, seed):
    """The step from a letter to its nearest neighbour, and the step to a neighbour roughly at
    a right angle to it. None if there is no such pair."""
    away = points - points[seed]
    near = np.argsort(np.linalg.norm(away, axis=1))[1:9]
    u = away[near[0]]
    for v in away[near[1:]]:
        cosine = abs(u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6)
        if cosine < .64 and np.linalg.norm(v) < 1.9 * np.linalg.norm(u):      # 50 to 130 degrees
            return u, v
    return None


def grow(points, seed):
    """{(row, column): index of the letter}: the lattice that grows from the letter `seed`."""
    steps = first_steps(points, seed)
    if steps is None:
        return {}
    found, local, used, queue = {(0, 0): seed}, {(0, 0): steps}, {seed}, deque([(0, 0)])
    while queue:
        here = queue.popleft()
        start, (right, down) = points[found[here]], local[here]
        for dr, dc, step in ((0, 1, right), (0, -1, -right), (1, 0, down), (-1, 0, -down)):
            there = here[0] + dr, here[1] + dc
            if there in found or max(map(abs, there)) > 16:
                continue
            away = points - start - step
            miss = away[:, 0] ** 2 + away[:, 1] ** 2               # squared distances
            i = int(miss.argmin())
            if i in used or miss[i] > .36 ** 2 * (step @ step):
                continue
            real = (points[i] - start) * (dr + dc)                 # always to the right or down
            found[there] = i
            used.add(i)
            queue.append(there)
            # the next step is mostly the old one, and a little the one just measured
            local[there] = (.7 * right + .3 * real, down) if dc else (right, .7 * down + .3 * real)
    return found


def fit_mesh(lattice, points):
    """Surface through a grown lattice, or None if it is not a letter grid.
    The words of a text page can form a lattice too, but not a regular one: 90 % of the
    letters lie within .26 cell or more of the surface there, and within .15 cell or less on
    the bent sheets of the videos. The limit is in the middle (.2)."""
    if len(lattice) < MIN_LETTERS:
        return None
    rc, xy = np.array(list(lattice)), points[list(lattice.values())]
    down, right = np.linalg.lstsq(np.c_[rc, np.ones(len(rc))], xy, rcond=None)[0][:2]
    if right[0] * down[1] - right[1] * down[0] < 0:
        rc, down, right = rc[:, ::-1], right, down                 # never a mirrored grid
    # quarter turns until the rows run from left to right in the image: most sheets are held
    # upright, and then the first rotation that is read is the right one
    for _ in range(int(np.argmax([right[0], -down[0], -right[0], down[0]]))):
        rc = np.c_[rc[:, 1], -rc[:, 0]]
    for axis in (0, 1):          # words under the grid can hang on as an extra, half empty row
        while True:
            lines, count = np.unique(rc[:, axis], return_counts=True)
            weak = [v for v in (lines[0], lines[-1]) if count[lines == v] < .6 * np.median(count)]
            if not weak or len(lines) < 8:
                break
            keep = ~np.isin(rc[:, axis], weak)
            rc, xy = rc[keep], xy[keep]
    rc = rc - rc.min(axis=0)
    rows, cols = (int(n) + 1 for n in rc.max(axis=0))
    if not (8 <= rows <= 16 and 8 <= cols <= 16) or len(rc) < .9 * rows * cols:
        return None
    coef, distance = fit_surface(rc + .5, xy, 1.5)
    mesh = Mesh(rows, cols, coef)
    quad = mesh.quad()
    pitch = np.sqrt(abs(cv.contourArea(quad)) / (rows * cols))
    side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1) / [cols, rows, cols, rows]
    if not cv.isContourConvex(quad) or side.min() < .3 * side.max() \
            or np.percentile(distance, 90) > .2 * pitch:
        return None
    return mesh


def largest_mesh(points):
    """Grow from several letters near the middle: from one letter the lattice can come out
    slanted (a missing neighbour) or stop early (a hidden letter)."""
    best = None
    for tries, seed in enumerate(np.argsort(np.linalg.norm(points - np.median(points, axis=0), axis=1))[:24:2]):
        # on 230 real frames with a grid one of the first 3 letters was good enough. Without a
        # grid all 12 were tried, and the video stood still for half a second.
        if best is None and tries == 4:
            return None
        mesh = fit_mesh(grow(points, seed), points)
        if mesh is None:
            continue
        if best and (mesh.rows, mesh.cols) == (best.rows, best.cols):
            break                                                  # two starts agree
        if best is None or mesh.rows * mesh.cols > best.rows * best.cols:
            best = mesh
        if best.rows * best.cols > .75 * len(points):
            break                                                  # nearly all letters are used
    return best


def find_mesh(gray):
    """Mesh of the letter grid in the frame, or None."""
    points, area, mask = letter_points(gray)
    if len(points) < MIN_LETTERS:
        return None
    for inside in closed_regions(mask, points):
        letters = inside & (area > .22 * np.percentile(area[inside], 70))      # no dots, no dust
        if MIN_LETTERS <= letters.sum() <= 900:
            mesh = largest_mesh(points[letters])
            if mesh is not None:
                return mesh
    return None
