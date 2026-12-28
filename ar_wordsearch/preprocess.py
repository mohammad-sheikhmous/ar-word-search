"""T1: filtering and binarisation."""
import cv2 as cv
import numpy as np

CELL = 48              # side of one cell in every rectified grid (px)

def binarize(gray, block=31, c=10):
    """Ink = white. Adaptive threshold [L7 · cell 4]."""
    return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,  # [L7 · cell 3-5]
                                cv.THRESH_BINARY_INV, block, c)

def ratio_ink(gray, k, sigma):
    """Ink = white where a pixel is at least k (e.g. 0.08 = 8 %) darker than its
    neighbourhood (a Gaussian blur with this sigma).
    Like the adaptive threshold above, but the margin is a share of the local brightness,
    not a fixed number of grey levels. In a shadow the paper and the ink both get darker
    by the same factor, so the gap between them shrinks below 10 grey levels and
    binarize() loses the frame line; a ratio does not change (low-light photos 2, 4, 5 in
    results/T1/t1_lighting_summary.md). Not in lectures: a variant of [L7 · cell 4], with
    the Gaussian blur of [L2/3 · cell 19].

    A wide blur has no fine detail, so it is computed on a copy that is `step` times smaller
    (much faster; the masks differ in 0.3-3.4 % of the pixels on the low-light photos)."""
    step, (h, w) = max(1, int(sigma // 3)), gray.shape
    small = cv.resize(gray, (max(1, w // step), max(1, h // step)), interpolation=cv.INTER_AREA)
    background = cv.GaussianBlur(small, (0, 0), sigma / step)             # [L2/3 · cell 19-20]
    background = cv.resize(background, (w, h), interpolation=cv.INTER_LINEAR)  # [L1 · cell 18]
    return cv.compare(gray, cv.convertScaleAbs(background, alpha=1 - k), cv.CMP_LT)

def ink(warped):
    """How much darker than the paper every pixel of a rectified grid is, from 0 (paper) to 1.
    The paper is the brightest value nearby, smoothed. Dividing by it removes shadows. It
    changes slowly, so a copy of a quarter of the size is enough (not in lectures)."""
    small = cv.resize(warped, None, fx=.25, fy=.25, interpolation=cv.INTER_AREA)
    paper = cv.GaussianBlur(cv.dilate(small, np.ones((7, 7), np.uint8)), (0, 0), 4)
    paper = cv.resize(paper, warped.shape[::-1], interpolation=cv.INTER_LINEAR)
    return np.float32(np.clip(1 - warped / np.maximum(paper, 1.0), 0, 1))

def grid_pieces(dark):
    """Connected components of the letters: (labels, stats, middles). dark = ink(warped). A
    pixel belongs to a letter when it has 45 % of the darkness of the strongest ink."""
    strong = np.percentile(dark[::3, ::3], 97)
    return cv.connectedComponentsWithStats(np.uint8(dark > .45 * strong))[1:]  # not in lectures

def line_pieces(stats):
    """True for the components of a rectified grid that belong to printed lines (the frame,
    cell lines) and not to letters: longer than a cell, or thin, long and lying ON a cell
    border. A letter stands in the middle of its cell, so I and Arabic alef are kept."""
    x, y, w, h = stats[:, :4].T

    def on_border(start, length):                      # nearer than 0.2 cell to a cell border
        middle = (start + length / 2) % CELL
        return np.minimum(middle, CELL - middle) < .2 * CELL
    lines = (w > 1.15 * CELL) | (h > 1.15 * CELL)
    lines |= (h <= .17 * CELL) & (w >= .62 * CELL) & on_border(y, h)
    lines |= (w <= .17 * CELL) & (h >= .62 * CELL) & on_border(x, w)
    lines[0] = False                                   # the background
    return lines

def printed_lines(dark):
    """Mask (white) of the pieces of the frame and of cell lines inside a rectified grid, a
    little wider than the lines themselves. None when there are none. dark = ink(warped)."""
    labels, stats, _ = grid_pieces(dark)
    lines = line_pieces(stats)
    if not lines.any():
        return None
    return cv.dilate(np.uint8(lines[labels]) * 255, np.ones((5, 5), np.uint8))  # [L2/3 · cell 35-49]

def letter_boxes(dark):
    """Where is the letter of every cell? One threshold and one pass of connected components
    over the whole rectified grid (much faster than cell by cell). dark = ink(warped).
    Returns (has, box): has[r, c] = the cell contains a letter, box[r, c] = (x0, y0, x1, y1)
    around all its pieces, dots included (zeros for an empty cell)."""
    height, width = dark.shape
    rows, cols = height // CELL, width // CELL
    _, stats, middle = grid_pieces(dark)
    x, y, w, h, area = stats.T
    c, r = np.int32(middle.T // CELL)
    keep = (area >= 8) & ~line_pieces(stats) & (r < rows) & (c < cols)
    keep[0] = False                                    # the background
    # broken bits of the printed frame lie completely in the outer strip, letters never do
    strip = .24 * CELL
    keep &= (x + w > strip) & (y + h > strip) & (x < width - strip) & (y < height - strip)
    cell, x, y, w, h, area = (v[keep] for v in (r * cols + c, x, y, w, h, area))
    largest = np.zeros(rows * cols)
    np.maximum.at(largest, cell, area)
    part = area >= .04 * largest[cell]                 # smaller pieces are dust, not dots
    low, high = np.full((rows * cols, 2), np.inf), np.full((rows * cols, 2), -np.inf)
    np.minimum.at(low, cell[part], np.stack([x, y], 1)[part])
    np.maximum.at(high, cell[part], np.stack([x + w, y + h], 1)[part])
    has, box = largest > 0, np.hstack([low, high])
    box[~has] = 0
    return has.reshape(rows, cols), box.reshape(rows, cols, 4)

def otsu(gray):
    """[L7 · cell 10]"""
    blur = cv.GaussianBlur(gray, (5, 5), 0)  # [L2/3 · cell 19-20]
    return cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)[1]  # [L7 · cell 9-10]

def motion_blur(img, k=9, angle=0):
    """Artificial motion blur along a line of k pixels at `angle` degrees (0 = horizontal).
    The kernel is one line of ones (sum 1), rotated (not in lectures)."""
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    if angle:
        R = cv.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1)   # [L1 · cell 22]
        kernel = cv.warpAffine(kernel, R, (k, k))  # [L1 · cell 22]
    return cv.filter2D(img, -1, kernel / kernel.sum())  # not in lectures

FILTERS = {
    "none": lambda g: g,
    "gaussian": lambda g: cv.GaussianBlur(g, (5, 5), 0),         # [L2/3 · cell 20]
    "median": lambda g: cv.medianBlur(g, 5),                     # [L2/3 · cell 20]
    "bilateral": lambda g: cv.bilateralFilter(g, 7, 50, 50),     # not in lectures
}
