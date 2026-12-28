"""T2: find the frame, rectify, count rows/cols, map cells."""
from dataclasses import dataclass
from functools import cached_property
import cv2 as cv
import numpy as np
from .bent import Mesh, find_mesh, sample
from .preprocess import CELL, ratio_ink

SIDE = 480             # size of the test picture in analyse()

@dataclass
class Grid:
    rows: int
    cols: int
    corners: np.ndarray   # frame corners in the image, clockwise
    H: np.ndarray         # image -> square-cell grid
    H_inv: np.ndarray     # square-cell grid -> image
    gray: np.ndarray      # the picture in which it was found
    mesh: Mesh = None     # only for bent paper: the surface through the letters

    @cached_property
    def warped(self):
        """The grid as a straight picture for reading, (rows*CELL, cols*CELL). It is made when
        it is first used, because the live tracker warps the picture itself."""
        if self.mesh is not None:
            return sample(self.gray, self.mesh.nodes(), flags=cv.INTER_CUBIC)
        return cv.warpPerspective(self.gray, self.H, (self.cols * CELL, self.rows * CELL),  # [L2/3 · cell 12]
                                  flags=cv.INTER_CUBIC)

    def center(self, r, c):
        if self.mesh is not None:                                # bent paper: on the surface
            return self.mesh.at((r + .5, c + .5))[0]
        p = np.float32([[[(c + .5) * CELL, (r + .5) * CELL]]])
        return cv.perspectiveTransform(p, self.H_inv)[0, 0]      # [L6 · cell 86]

    def neighbors(self, r, c):
        return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < self.rows and 0 <= c + dc < self.cols]

def order_corners(pts):
    """Clockwise, starting at the corner nearest the image top-left (new code).
    The true reading direction is decided in T3 by trying 4 rotations."""
    d = pts - pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    return np.roll(pts, -np.argmin(pts.sum(axis=1)), axis=0)

def lattice(profile):
    """Projection profile -> (count, first center, pitch), or None (new code)."""
    on = np.r_[0, (profile > 0.02 * profile.max()).astype(np.int8), 0]
    edges = np.flatnonzero(np.diff(on))
    if len(edges) < 16:                                          # fewer than 8 runs of ink
        return None
    # drop runs with very little ink: Arabic dots under a row (B1) made a small extra run
    # and an 11th "row" (a weak run has < 25 % of the ink of a typical row)
    mass = np.array([profile[a:b].sum() for a, b in zip(edges[::2], edges[1::2])])
    centers = ((edges[::2] + edges[1::2]) / 2)[mass >= 0.25 * np.median(mass)] # لأن الوسيط أقل تأثراً بالقيم الشاذة
    n = len(centers)
    if not 8 <= n <= 16:
        return None
    pitch = (centers[-1] - centers[0]) / (n - 1)
    if np.abs(np.diff(centers) - pitch).max() > 0.3 * pitch:     # must be regular
        return None
    # the rows (or columns) must fill the whole frame: in a shadow the last rows can
    # vanish and a 10x10 grid looked like 9x10 or 8x10 (they covered only 80-93 %;
    # every true grid tested covers >= 99 %)
    if n * pitch < 0.96 * len(profile):
        return None
    return n, centers[0], pitch

def square_warp(quad, w, h):
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv.getPerspectiveTransform(np.float32(quad), dst)     # [L2/3 · cell 12]

def rect(rows, cols, cell=CELL):
    """Corners of the warped grid."""
    w, h = cols * cell, rows * cell
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])

def transform(pts, H):
    return cv.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)  # [L6 · cell 86]

def warp(gray, quad, rows, cols, cell=CELL, bend=None, flags=cv.INTER_LINEAR):
    """The grid as a straight picture with `cell` px per cell. Flat paper: one homography.
    Bent paper: every cell is taken from its own place on the surface (bent.py).
    flags: linear interpolation is fast; cubic keeps small letters sharper, for reading
    (Arabic letters on 16 real frames per video: 87.6 -> 88.8 % and 90.8 -> 91.4 %)."""
    if bend is None:
        H = square_warp(quad, cols * cell, rows * cell)
        return cv.warpPerspective(gray, H, (cols * cell, rows * cell), flags=flags)  # [L2/3 · cell 12]
    back = np.linalg.inv(square_warp(quad, cols * CELL, rows * CELL))
    return sample(gray, transform(bend, back).reshape(bend.shape), cell, flags)

def letter_ink(gray, quad):
    """(M, ink, m): the inside of a quadrilateral as a test picture of SIDE x SIDE px that shows
    only letter-sized pieces of ink. M: homography image -> test picture; m: the width of the
    border that was cut off."""
    M = square_warp(quad, SIDE, SIDE)
    warped = cv.warpPerspective(gray, M, (SIDE, SIDE))           # [L2/3 · cell 12]
    # median first [L2/3 · cell 20]: with camera noise (sigma >= 12) or salt-and-pepper the
    # threshold turned every noise speck into a "letter" and the lattice was lost
    # (results/T1/t1_filters_summary.md). Only this detection test is filtered, not the reading.
    # Ink = 15 % darker than the surroundings (sigma 16 px, about a third of a cell), so
    # letters in a shadow still count (results/T1/t1_lighting_summary.md).
    ink = ratio_ink(cv.medianBlur(warped, 5), 0.15, 16)  # [L2/3 · cell 19-20]
    # cut off the frame line. Keep this small: with 16 rows the first letters start only
    # ~7 px inside the frame, and cutting them moved the lattice (m=12 gave 8.5 px error).
    # The frame itself is removed below anyway, because it is a very long blob.
    m = 4
    ink = ink[m:-m, m:-m]
    # keep letter-sized blobs only: drops cell lines and their broken pieces
    _, labels, st, _ = cv.connectedComponentsWithStats(ink)  # not in lectures
    w, h, area = st[:, 2], st[:, 3], st[:, 4]
    keep = (w < 60) & (h < 60) & (area >= 12) & ~((h <= 4) & (w >= 8)) & ~((w <= 2) & (h >= 8))
    keep[0] = False                                              # background
    return M, np.uint8(keep[labels]) * 255, m

def analyse(gray, quad):
    """Does this quadrilateral contain a regular lattice of letters?"""
    M, ink, m = letter_ink(gray, quad)
    xs, ys = lattice(ink.sum(axis=0, dtype=float)), lattice(ink.sum(axis=1, dtype=float))
    if xs is None or ys is None:
        return None
    cols, x0, px = xs
    rows, y0, py = ys
    l, t = x0 - px / 2 + m, y0 - py / 2 + m
    r, b = l + cols * px, t + rows * py
    box = np.float32([[[l, t], [r, t], [r, b], [l, b]]])
    outer = cv.perspectiveTransform(box, np.linalg.inv(M))[0]    # [L6 · cell 86]
    H = square_warp(outer, cols * CELL, rows * CELL)
    return Grid(rows, cols, quad, H, np.linalg.inv(H), gray)

def shrink(frame, width=640):
    """(grey picture, a copy that is at most `width` px wide, scale of the copy)."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)                 # [L1 · cell 8]
    s = min(1.0, width / gray.shape[1])
    return gray, cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA), s  # [L1 · cell 18]

def frame_ink(small):
    """Ink = 8 % darker than the surroundings: keeps the frame line closed in shadows."""
    return ratio_ink(small, 0.08, 8)

def quadrilaterals(mask):
    """(all contours of an ink mask, the large convex quadrilaterals, smallest first)."""
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)   # [L5 · cell 26]
    quads = []
    for c in contours:
        # skip tiny shapes. 1.5 % of the frame (was 3 %): a 12x12 grid with 12 px cells is
        # still read at ~90 % (results/t4_cell_size.json); smaller grids read badly anyway
        if cv.contourArea(c) < 0.015 * mask.size:  # not in lectures
            continue
        q = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)  # not in lectures
        if len(q) == 4 and cv.isContourConvex(q):  # not in lectures
            quads.append(q)
    return contours, sorted(quads, key=cv.contourArea)[:20]

def exact_corners(gray, quad, s):
    """(corners of a quadrilateral of the small copy, the same after the search for the exact
    place in the full picture), both clockwise in px of the full picture."""
    pts = order_corners(quad.reshape(4, 2).astype(np.float32) / s)
    return pts, cv.cornerSubPix(gray, pts.copy(), (5, 5), (-1, -1),   # not in lectures
                                (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 0.05))

def detect(frame, width=640, bent=True):
    """Return a Grid, or None when there is no grid. bent=False skips the slower search for
    a bent sheet, which runs only when no flat grid was found."""
    gray, small, s = shrink(frame, width)
    # test every candidate and keep the one with most cells: with cell lines,
    # an inner block of the grid also looks like a (smaller) grid
    best = None
    for q in quadrilaterals(frame_ink(small))[1]:
        grid = analyse(gray, exact_corners(gray, q, s)[1])
        if grid and (best is None or grid.rows * grid.cols > best.rows * best.cols):
            best = grid
    return best if best or not bent else detect_bent(gray)

def detect_bent(gray):
    """Bent paper, or a frame with a hidden corner: the grid is found from its letters.
    H and the corners are the best flat approximation; `mesh` holds the bend."""
    mesh = find_mesh(gray)
    if mesh is None:
        return None
    H = mesh.homography()
    H_inv = np.linalg.inv(H)
    return Grid(mesh.rows, mesh.cols, transform(rect(mesh.rows, mesh.cols), H_inv), H, H_inv, gray, mesh)
