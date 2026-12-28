"""T6.4 Morphology and connected components (NumPy only). White (non-zero) = object."""
import numpy as np


def _slide(img, kernel, op, outside, iterations):
    """out(y, x) = op over all img(y + i, x + j) where the kernel is 1.
    The loop goes over the few kernel cells, not over the pixels: each step combines one
    shifted copy of the whole image. The anchor is the kernel centre, as in OpenCV."""
    kernel = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if not kernel.any():
        raise ValueError("empty structuring element")
    (h, w), (kh, kw) = img.shape, kernel.shape
    top, left = kh // 2, kw // 2
    out = img
    for _ in range(iterations):
        padded = np.pad(out, ((top, kh - 1 - top), (left, kw - 1 - left)), constant_values=outside)
        views = [padded[i:i + h, j:j + w] for i, j in np.argwhere(kernel)]
        out = views[0].copy()
        for view in views[1:]:
            op(out, view, out=out)
    return out.copy() if iterations == 0 else out


def erode(img, kernel=None, iterations=1):
    """Minimum under the kernel: a pixel stays white only if ALL kernel pixels are white (AND
    window, lecture 4). Outside the image counts as white, so the image edge does not erode."""
    return _slide(img, kernel, np.minimum, np.iinfo(img.dtype).max, iterations)


def dilate(img, kernel=None, iterations=1):
    """Maximum under the kernel: white if ANY kernel pixel is white (OR window, lecture 4).
    Like OpenCV the kernel is not mirrored; that matters only for a non-symmetric kernel."""
    return _slide(img, kernel, np.maximum, np.iinfo(img.dtype).min, iterations)


def opening(img, kernel=None):
    """Erode, then dilate: removes white specks smaller than the kernel [L2/3 · cell 43]."""
    return dilate(erode(img, kernel), kernel)


def closing(img, kernel=None):
    """Dilate, then erode: fills black holes and gaps smaller than the kernel [L2/3 · cell 46]."""
    return erode(dilate(img, kernel), kernel)


def connected_components(img, connectivity=8):
    """Give every connected white blob its own number. Returns (count, labels); label 0 is the
    background and is included in count, as in cv.connectedComponents.

    Two-pass algorithm on RUNS (horizontal stretches of white pixels) instead of single pixels:
    1. find all runs;  2. a run touches the runs of the row above that overlap it (with 8
    neighbours also diagonally: one column more on each side); write these pairs down;
    3. union-find merges the runs of each pair;  4. every pixel gets the number of its run.
    Blobs are numbered in reading order of their first pixel (OpenCV may number differently)."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    h, w = img.shape
    labels = np.zeros((h, w), np.int32)
    # 1. runs [start, end) of each row: where 0 -> 1 and where 1 -> 0
    step = np.diff(np.pad((img != 0).astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(step == 1)
    ends = np.nonzero(step == -1)[1]
    n = len(rows)
    if n == 0:
        return 1, labels
    # 2. overlaps with the row above. Positions as one increasing number (row * stride + column),
    # with 2 spare columns so that different rows never touch: a binary search finds them all.
    stride, reach = w + 2, int(connectivity == 8)
    first, last = rows * stride + starts, rows * stride + ends
    lo = np.searchsorted(last, first - stride - reach, side="right")   # above: end > start - reach
    hi = np.searchsorted(first, last - stride + reach, side="left")    # above: start < end + reach
    # 3. union-find: parent[i] leads to the smallest run number of the blob
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]      # shorten the path for the next search
            i = parent[i]
        return i

    for run, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
        for above in range(a, b):
            p, q = find(run), find(above)
            parent[max(p, q)] = min(p, q)
    roots = np.array([find(i) for i in range(n)])
    names, number = np.unique(roots, return_inverse=True)              # 0, 1, 2 ... in order
    # 4. white pixels in reading order are exactly the runs one after another
    labels[img != 0] = np.repeat(number.ravel() + 1, ends - starts)
    return len(names) + 1, labels


def component_stats(count, labels):
    """(stats, centroids) as in cv.connectedComponentsWithStats: one row per label with
    x, y, width, height, area; and the mean (x, y) of its pixels."""
    h, w = labels.shape
    flat = labels.ravel()
    x, y = np.tile(np.arange(w), h), np.repeat(np.arange(h), w)
    area = np.bincount(flat, minlength=count)
    low, high = np.full((2, count), max(h, w)), np.full((2, count), -1)
    for axis, values in enumerate((x, y)):
        np.minimum.at(low[axis], flat, values)
        np.maximum.at(high[axis], flat, values)
    stats = np.c_[low.T, (high - low + 1).T, area].astype(np.int32)
    centroids = np.c_[np.bincount(flat, x, count), np.bincount(flat, y, count)] \
        / np.maximum(area, 1)[:, None]
    return stats, centroids
