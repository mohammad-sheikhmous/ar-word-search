"""T6.2 Inverse warping with bilinear interpolation (NumPy only, no loop over pixels)."""
import numpy as np


def bilinear_sample(img, x, y, border=0):
    """Grey (h, w) or colour (h, w, c) image values at real-valued positions x, y (same shape).

    A point between 4 pixels takes their weighted mean; with a, b = the fractions of x and y:
        (1-a)(1-b) I[y0, x0] + a(1-b) I[y0, x0+1] + (1-a)b I[y0+1, x0] + ab I[y0+1, x0+1]
    Outside the image the value is `border` (like cv.BORDER_CONSTANT)."""
    h, w = img.shape[:2]
    # a ring of border pixels around the image: a neighbour outside the image is then an
    # ordinary pixel, and no special case is needed
    padded = np.full((h + 2, w + 2) + img.shape[2:], border, np.float64)
    padded[1:-1, 1:-1] = img
    # everything further out than one pixel is also pure border, so clip there (nan -> outside)
    x = np.clip(np.where(np.isfinite(x), x, -1), -1, w)
    y = np.clip(np.where(np.isfinite(y), y, -1), -1, h)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    a, b = x - x0, y - y0
    if img.ndim == 3:
        a, b = a[..., None], b[..., None]      # the same weight for every channel
    left, top = x0 + 1, y0 + 1                 # +1: position in the padded image
    right, bottom = np.minimum(left + 1, w + 1), np.minimum(top + 1, h + 1)
    out = ((1 - b) * ((1 - a) * padded[top, left] + a * padded[top, right])
           + b * ((1 - a) * padded[bottom, left] + a * padded[bottom, right]))
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(img.dtype)


def warp_perspective(img, H, size, border=0):
    """Same call as cv.warpPerspective(img, H, (width, height)); H maps source -> output.

    Inverse warping: go through the OUTPUT pixels and ask, with H^-1, where each one comes
    from in the source. Every output pixel gets exactly one value. (Forward warping would
    leave holes where the image is stretched, and write twice where it shrinks.)"""
    width, height = size
    x, y = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    G = np.linalg.inv(np.asarray(H, np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = G[2, 0] * x + G[2, 1] * y + G[2, 2]
        src_x = (G[0, 0] * x + G[0, 1] * y + G[0, 2]) / w
        src_y = (G[1, 0] * x + G[1, 1] * y + G[1, 2]) / w
    return bilinear_sample(img, src_x, src_y, border)
