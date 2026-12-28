"""T6.3 Template matching with Normalized Cross-Correlation (NumPy only).

NCC(I, T) = sum (I - mean I)(T - mean T) / sqrt( sum (I - mean I)^2 * sum (T - mean T)^2 )

It is the cosine of the angle between the two images as vectors, after removing their means:
1 = same pattern, 0 = unrelated, -1 = negative. This is cv.TM_CCOEFF_NORMED [L6 · cell 72].
"""
import numpy as np


def ncc(a, b):
    """NCC of two images of the same size: one number (a normalised letter vs one template)."""
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    size = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / size) if size > 1e-9 else 0.0     # a flat image has no pattern


def ssd(a, b):
    """Sum of squared differences: 0 = identical (cv.TM_SQDIFF)."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float((d * d).sum())


def window_sums(img, h, w):
    """Sum of every h x w window, from an integral image: 4 look-ups per window, whatever
    its size."""
    S = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    S[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    return S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]


def correlate(img, tpl):
    """sum over the window of I * T, for every position where T fits inside I.
    Correlation = product in the frequency domain, F(I) * conj(F(T)) [L4 · cell 14: FFT], which
    is much faster than sliding the template."""
    h, w = tpl.shape
    spectrum = np.fft.rfft2(img) * np.conj(np.fft.rfft2(tpl, s=img.shape))
    return np.fft.irfft2(spectrum, s=img.shape)[:img.shape[0] - h + 1, :img.shape[1] - w + 1]


def _prepare(image, template):
    image, template = np.asarray(image, np.float64), np.asarray(template, np.float64)
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("grey images only")
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("the template is larger than the image")
    return image, template


def match_ncc(image, template):
    """NCC at every position: an (H-h+1) x (W-w+1) map, like
    cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED). Flat windows score 0."""
    image, template = _prepare(image, template)
    h, w = template.shape
    t = template - template.mean()
    # t sums to 0, so "minus the mean of the window" disappears from the numerator:
    # sum (I - mean I) t = sum I t. (Removing one constant from I only keeps the FFT precise.)
    image = image - image.mean()
    numerator = correlate(image, t)
    total, squares = window_sums(image, h, w), window_sums(image * image, h, w)
    energy = squares - total ** 2 / (h * w)            # sum (I - mean I)^2 of each window
    # rounding leaves ~1e-9 instead of 0 in a flat window: treat that as flat
    flat = energy <= 1e-9 * max(float((image * image).max()) * h * w, 1e-12)
    t_energy = (t * t).sum()
    if t_energy <= 1e-9:
        return np.zeros_like(numerator)
    out = numerator / np.sqrt(np.where(flat, 1, energy) * t_energy)
    return np.where(flat, 0, np.clip(out, -1, 1))


def match_ssd(image, template):
    """SSD at every position, like cv.TM_SQDIFF: sum I^2 - 2 sum I T + sum T^2."""
    image, template = _prepare(image, template)
    h, w = template.shape
    out = window_sums(image * image, h, w) - 2 * correlate(image, template) + (template ** 2).sum()
    return np.maximum(out, 0)


def best_match(scores):
    """((x, y), score) of the highest value of a score map (cv.minMaxLoc)."""
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    return (int(x), int(y)), float(scores[y, x])
