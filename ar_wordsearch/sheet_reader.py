"""T3 (English): read all letters of a sheet together, by template matching.

A printed sheet has ONE font and ONE letter size, and one frame has ONE blur. letters.read_cell
cannot use this: it looks at one cell at a time, cuts the letter out with a threshold and
compares its shape with all fonts. In small cells (under ~25 px in the frame) the strokes
melt together, the cut-out shape is wrong, and so is the letter.

Here nothing is cut out. The grey letters are compared with templates that have the size and
the blur the letters really have in this frame:
  1. ink = how much darker than the paper a pixel is (0..1), so shadows do not matter;
  2. every cell is centred on the box around its letter and shrunk to 32x32 px;
  3. 8 fonts x 5 letter sizes x 4 blurs are tried on the whole sheet, and the 3 combinations
     that match all the letters best are kept;
  4. score of a letter = the best normalised cross-correlation (TM_CCOEFF_NORMED,
     [L6 · cell 72]) over these 3 templates and small shifts of up to 2 px;
  5. the scores of several frames are averaged (tracker.py), and then the doubtful letters are
     compared again with the clear letters of the same sheet, because these have exactly its
     font (use_own_letters).

The letters of the fonts are stored as pictures in english_glyphs.npz, so the application
needs neither the fonts nor Pillow (evaluate/make_english_glyphs.py draws them once).
"""
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2 as cv
import numpy as np

from .preprocess import CELL, ink, letter_boxes, printed_lines

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GLYPH_FILE = Path(__file__).with_name("english_glyphs.npz")
SIZE = 32                                  # px of one cell in the comparison
SIZES = (.34, .42, .50, .58, .66)          # height of the capital letters, in cells
BLURS = (.7, 1.2, 1.8, 2.5)                # sigma in px of the 32 px cell
SHIFT = 2                                  # px: the centre of a blurred letter is not exact
KEEP = 3                                   # styles (font, size, blur) kept for one sheet
# use_own_letters, chosen on 87 real frames of the four videos (both languages, the same values)
CLEAR = .01                                # best letter this much ahead: a clear example
DOUBT = .2                                 # letters this near to the best one are compared again
TRUST = .7                                 # weight of the old score in that comparison


@lru_cache(maxsize=1)
def glyphs():
    """(font names, pictures: fonts x 26 x 128 x 128 from 0 to 1, letter height of each font)."""
    with np.load(GLYPH_FILE) as data:
        return [str(n) for n in data["fonts"]], data["glyphs"].astype(np.float32) / 255, data["height"]


def unit(v):
    """Zero mean and length 1 along the last axis: then the dot product of two is their NCC."""
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def barred(plain, height, left, right, bottom):
    """The letter I or J with a bar at the top (and the bottom), drawn onto the plain letter.
    left and right: how far the bar goes from the stem, in letter heights."""
    ys, xs = np.nonzero(plain[round(plain.shape[0] / 2) - 3:][:6] > .5)    # the stem, half way up
    x0, x1 = xs.min(), xs.max() + 1
    bar, middle = max(2, round(.8 * (x1 - x0))), plain.shape[0] / 2
    out = plain.copy()
    for top in (round(middle - height / 2), round(middle + height / 2) - bar)[:1 + bottom]:
        out[top:top + bar, round(x0 - left * height):round(x1 + right * height)] = 1
    return out


@lru_cache(maxsize=None)
def templates(font, size, blur):
    """The letters of one style as unit vectors (28 x 1024): A-Z, then I and J with bars. These
    two letters are printed in two forms: without the second one, all nine I of
    examples/example_2.jpg were read as T, and then the J as I."""
    _, pictures, height = glyphs()
    scale = size * SIZE / float(height[font])
    side = pictures.shape[-1]
    move = np.float32([[scale, 0, SIZE / 2 - side / 2 * scale], [0, scale, SIZE / 2 - side / 2 * scale]])
    out = []
    tall = float(height[font])
    second = (barred(pictures[font][8], tall, .2, .2, True), barred(pictures[font][9], tall, .2, 0, False))
    for letter in (*pictures[font], *second):
        letter = cv.GaussianBlur(letter, (0, 0), max(.3 / scale, .1))      # before shrinking: no aliasing
        letter = cv.warpAffine(letter, move, (SIZE, SIZE))                 # [L1 · cell 22]
        out.append(cv.GaussianBlur(letter, (0, 0), blur).ravel())          # [L2/3 · cell 20]
    return unit(np.stack(out))


def warm_up():
    """Build all templates once, in the reading process, before the camera starts."""
    cv.setNumThreads(1)
    styles = product(range(len(glyphs()[0])), SIZES, BLURS)
    return (sum(len(templates(*style)) for style in styles),)


def cell_pictures(warped):
    """Every cell as unit vectors, once for each small shift: cells x shifts x 1024."""
    rows, cols = warped.shape[0] // CELL, warped.shape[1] // CELL
    dark = ink(warped)
    has, box = letter_boxes(dark)
    lines = printed_lines(dark)
    if lines is not None:
        dark[lines > 0] = 0
    edge = int(.13 * CELL)                 # the rest of the printed frame; no letter comes so near
    dark[:edge], dark[-edge:], dark[:, :edge], dark[:, -edge:] = 0, 0, 0, 0
    # middle of the letter's box; an empty cell keeps its own middle
    c, r = np.meshgrid(np.arange(cols) + .5, np.arange(rows) + .5)
    middle = np.dstack([c, r]) * CELL
    boxed = np.where(has[..., None], (box[..., :2] + box[..., 2:]) / 2, middle)
    middle = np.clip(boxed, middle - .3 * CELL, middle + .3 * CELL)
    # cut all cells at once from the shrunk picture
    pad = SIZE // 2
    small = cv.resize(dark, (cols * SIZE, rows * SIZE), interpolation=cv.INTER_AREA)
    small = cv.copyMakeBorder(small, pad, pad, pad, pad, cv.BORDER_CONSTANT)
    x, y = np.int32(np.round(middle * SIZE / CELL + pad - SIZE / 2)).reshape(-1, 2).T
    k, out = np.arange(SIZE), []
    for dy, dx in product(range(-SHIFT, SHIFT + 1), repeat=2):
        row = np.clip(y + dy, 0, small.shape[0] - SIZE)[:, None, None] + k[None, :, None]
        col = np.clip(x + dx, 0, small.shape[1] - SIZE)[:, None, None] + k[None, None, :]
        out.append(small[row, col].reshape(rows * cols, -1))
    return unit(np.stack(out, axis=1))


def choose_styles(pictures):
    """The styles that explain the whole sheet best: each cell gives the score of its best
    letter, and the mean over ~96 cells (no shift) ranks the styles."""
    cells = pictures[:, pictures.shape[1] // 2]
    cells = cells[::max(1, len(cells) // 96)]
    styles = list(product(range(len(glyphs()[0])), SIZES, BLURS))
    score = [float((cells @ templates(*s).T).max(axis=1).mean()) for s in styles]
    return [styles[i] for i in np.argsort(score)[::-1][:KEEP]]


def use_own_letters(pictures, scores):
    """Compare the doubtful cells with the clear letters of the same sheet (both languages).
    Our fonts are never exactly the font of the sheet, so R and H, or two Arabic letters with
    the same body, can score nearly the same. But the sheet shows every letter several times:
    the average of the clear cells of a letter is a template in the right font, size and blur.
    pictures: cells x shifts x 1024 (cell_pictures). scores: cells x letters, from our fonts.
    Returns the new scores; the winner of a doubtful cell gets the score of its old best letter."""
    cells, middle, count = np.arange(len(scores)), pictures.shape[1] // 2, scores.shape[1]
    top, first = scores.max(axis=1, keepdims=True), scores.argmax(axis=1)
    current = scores
    for _ in range(2):                                             # the second time with better examples
        second, best = np.argsort(current, axis=1)[:, -2:].T
        clear = current[cells, best] - current[cells, second] > CLEAR
        own = np.zeros((count, pictures.shape[2]), np.float32)     # stays zero: letter not seen clearly
        for letter in np.unique(best[clear]):
            examples = pictures[clear & (best == letter)]
            shift = (examples @ unit(examples[:, middle].mean(axis=0))).argmax(axis=1)
            own[letter] = unit(examples[np.arange(len(examples)), shift].mean(axis=0))
        seen = own.any(axis=1)
        again = (pictures.reshape(-1, own.shape[1]) @ own.T).reshape(len(cells), -1, count).max(axis=1)
        again += TRUST * scores
        near = seen & (top - scores < DOUBT) & seen[first][:, None]
        winner = np.where(near, again, -np.inf).max(axis=1, keepdims=True)
        current = np.where(near, top + again - winner, scores)
    return current


def read(warped):
    """(scores: cells x 26, the pictures of the cells, the chosen styles) for a rectified grid."""
    pictures = cell_pictures(warped)
    styles = choose_styles(pictures)
    bank = np.concatenate([templates(*s) for s in styles])
    scores = (pictures.reshape(-1, SIZE * SIZE) @ bank.T).reshape(len(pictures), -1, len(styles), 28)
    scores = scores.max(axis=(1, 2))
    scores[:, 8:10] = np.maximum(scores[:, 8:10], scores[:, 26:])          # I and J: the better form
    return scores[:, :26], pictures, styles


def decide(scores, pictures, alphabet):
    """Letters from the scores of one reading or the mean of several: the three best (letter,
    score) of every cell, rows x cols. scores: rows x cols x letters; a cell with zeros only was
    not read and becomes "?". pictures: from read(), zeros for a cell that a hand covers."""
    rows, cols, count = scores.shape
    scores = scores.reshape(-1, count)
    read = scores.any(axis=1)
    scores = use_own_letters(pictures, scores)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    cells = [[(alphabet[k], float(scores[i, k])) for k in top[i]] if read[i] else [("?", 0.0)] * 3
             for i in range(rows * cols)]
    return [cells[r * cols:(r + 1) * cols] for r in range(rows)]
