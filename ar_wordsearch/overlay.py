"""T5: the lines on the paper, the smoothing of the pose, and the status bar.

The lines are drawn once on a canvas in grid coordinates (Canvas), and again only when the
results change. Every frame the canvas is projected onto the photo with the homography of the
paper (project), so the lines stay glued to the letters while the paper moves.

There are two kinds of lines. The usual ones are half transparent. Those of the application
(studio/) are ink: the photo is multiplied by them, as with a real highlighter.
"""
import time
from collections import Counter
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import arabic
from .bent import cell_corners, centers
from .grid import CELL, rect, transform
from .search import unrotate
from .tracker import LOCK, LOST, READ, SEARCH, TRACK, VOTES

# line colours (BGR): the 8 of the example solutions, palette() finds more when needed
COLORS = [(60, 76, 231), (222, 134, 46), (96, 174, 39), (18, 156, 243), (173, 68, 142),
          (133, 160, 22), (147, 67, 232), (48, 112, 138)]
# the inks: so bright that a black letter is easy to read on every one of them
INKS = [(115, 127, 255), (255, 176, 92), (138, 208, 79), (43, 174, 255), (255, 147, 190),
        (204, 208, 47), (203, 138, 255), (46, 210, 198), (92, 228, 255), (214, 184, 169)]
ALPHA = 0.5                    # opacity of the lines
THICK = 0.6                    # their width, in cells
MARGIN = CELL // 2             # around the grid: on bent paper a line can leave the flat square
GLOW = 225                     # so bright does the paper get under ink, also in the shade
NAVY, GREY, RED, WHITE = (93, 54, 24), (125, 115, 108), (110, 110, 235), (255, 255, 255)
STATE_COLORS = {SEARCH: (125, 115, 108), LOCK: (18, 140, 230), READ: (18, 140, 230),
                TRACK: (80, 155, 40), LOST: (60, 60, 215)}
FONT = cv.FONT_HERSHEY_SIMPLEX


# ---------- 1. line colours ----------
def _lab(colors, opacity=ALPHA):
    """Colours as they look when drawn on white paper, in Lab: there the distance between two
    colours is close to the difference that the eye sees."""
    on_paper = np.float32(colors) * opacity + 255 * (1 - opacity)
    return cv.cvtColor(on_paper.reshape(-1, 1, 3) / 255, cv.COLOR_BGR2LAB).reshape(-1, 3)  # [L1 · cell 8]


@lru_cache(maxsize=16)
def palette(n, ink=False):
    """A different colour for each of n words. After the 8 fixed colours, the next one is
    always the candidate that is farthest from all colours used before. For 24 words the two
    most similar colours are as different as the green and the teal of the examples.
    ink: the bright colours of a highlighter, 10 fixed ones and then more in the same way."""
    colors, opacity = (INKS[:n], 1.0) if ink else (COLORS[:n], ALPHA)
    strength, light = ((70, 110, 150), (175, 210, 245)) if ink else ((140, 200), (80, 140, 200))
    hsv = np.stack(np.meshgrid(np.arange(0, 180, 5), strength, light), -1).reshape(-1, 1, 3)
    options = cv.cvtColor(np.uint8(hsv), cv.COLOR_HSV2BGR).reshape(-1, 3)       # [L1 · cell 8]
    if ink:                                    # not too dark for black letters, not too pale for white paper
        lab = _lab(options, 1.0)
        options = options[(lab[:, 0] > 62) & (np.linalg.norm(lab - (100, 0, 0), axis=1) > 32)]
    while len(colors) < n:
        gap = np.linalg.norm(_lab(options, opacity)[:, None] - _lab(colors, opacity)[None], axis=2).min(axis=1)
        colors.append(tuple(int(v) for v in options[gap.argmax()]))
    return colors


# ---------- 2. the canvas in grid coordinates ----------
def add_ink(part, mask, color, weight=ALPHA):
    """Put ink where the mask is, onto a layer of ink (in place, see Canvas). Ink is always full,
    but where it meets other ink the crossing has the colour between both (weight: the share of
    the new one). So the letter in a crossing stays easy to read."""
    old = cv.convertScaleAbs(mask, alpha=-weight, beta=255)
    new = cv.multiply(mask, cv.convertScaleAbs(part[..., 3], alpha=weight - 1, beta=255), scale=1 / 255)
    new = cv.merge([cv.convertScaleAbs(new, alpha=1 - v / 255) for v in (*color, 0)])
    cv.add(cv.multiply(part, cv.merge([old] * 4), scale=1 / 255), new, dst=part)


def small_number(number):
    """The place of a letter in its word, as a mask. Another typeface can be used, see Canvas.figure."""
    width, height = cv.getTextSize(str(number), FONT, .4, 1)[0]
    mask = np.zeros((height + 6, width + 1), np.uint8)
    cv.putText(mask, str(number), (0, height + 4), FONT, .4, 255, 1, cv.LINE_AA)
    return mask


class Canvas:
    """layer: rows*CELL x cols*CELL (and the margin) x 4. The first 3 channels are the colour
    already multiplied by its opacity, the 4th is the opacity (0..255).
    ink=True: the first 3 channels are the light that the ink takes away from white paper, the
    4th is where there is ink. In both cases 0 means: here the photo stays as it is."""
    def __init__(self, ink=False):
        self.key, self.bend, self.layer, self.redraws, self.ink = None, None, None, 0, ink
        self.show_numbers = False                # key b: the number of every letter in its word
        self.figure, self.taken = small_number, None       # number -> mask; how many numbers a cell has already

    def update(self, rows, cols, turn, hits, words, bend=None, marks=False, colors=None):
        """Draw the lines again if anything changed (then True). hits: {word: [(path, swaps)]}
        in reading orientation. marks: show where a path starts and ends (B2). colors: one per
        word, instead of the palette."""
        colors = colors or palette(len(words), self.ink)
        key = (rows, cols, turn, hits, tuple(words), marks, self.show_numbers, tuple(colors))
        if key == self.key and bend is self.bend:
            return False
        self.key, self.bend, self.redraws, self.taken = key, bend, self.redraws + 1, Counter()
        self.layer = np.zeros((rows * CELL + 2 * MARGIN, cols * CELL + 2 * MARGIN, 4), np.uint8)
        spots = centers(rows, cols, bend) + MARGIN
        # a line goes through the centre of EVERY cell: a free path (B2) has turns, and on bent
        # paper a straight word is not straight either
        lines = [(np.float32([spots[unrotate(r, c, turn, rows, cols)] for r, c in path]), color)
                 for word, color in zip(words, colors) for path, _ in hits.get(word, [])]
        for draw, wanted in ((self._line, True), (self._ends, marks), (self._numbers, self.show_numbers)):
            for points, color in lines if wanted else ():          # the small marks lie over all lines
                draw(points, color)
        return True

    def _paint(self, draw, points, color, opacity):
        """Call draw(mask, points) on an empty mask and put this shape over the layer:
        new = shape * opacity + old * (1 - opacity)  [L6 · cell 99-102]. Where two words cross,
        both colours stay visible."""
        x0, y0 = np.maximum(np.int32(points.min(axis=0)) - CELL, 0)
        x1, y1 = np.int32(points.max(axis=0)) + CELL
        part = self.layer[y0:y1, x0:x1]                    # only this part of the canvas changes
        mask = np.zeros(part.shape[:2], np.uint8)
        draw(mask, np.int32(np.round(points - (x0, y0))))
        if self.ink:
            add_ink(part, mask, color, opacity)
            return
        new = cv.add(cv.convertScaleAbs(part, alpha=1 - opacity),
                     tuple(float(v) * opacity for v in (*color, 255)))
        cv.copyTo(new, mask, part)                                          # [L6 · cell 113-120]

    def _line(self, points, color):
        def draw(mask, pts):
            width = int(THICK * CELL)
            cv.polylines(mask, [pts], False, 255, width, cv.LINE_AA)
            for p in (pts[0], pts[-1]):                                     # rounded ends
                cv.circle(mask, tuple(map(int, p)), width // 2, 255, -1, cv.LINE_AA)
        self._paint(draw, points, color, ALPHA)

    def _ends(self, points, color):
        """B2: a ring around the first letter, an arrowhead just before the last one. Both leave
        the letters free."""
        def draw(mask, pts):
            cv.circle(mask, tuple(map(int, pts[0])), int(.42 * CELL), 255, 3, cv.LINE_AA)
            if len(pts) > 1:
                step = np.float32(pts[-1] - pts[-2])
                step /= max(np.linalg.norm(step), 1e-6)
                side = np.float32([-step[1], step[0]])
                tip = pts[-1] - .27 * CELL * step
                back = tip - .27 * CELL * step
                head = np.int32([tip, back + .2 * CELL * side, back - .2 * CELL * side])
                cv.fillConvexPoly(mask, head, 255, cv.LINE_AA)
        self._paint(draw, points, tuple(.6 * v for v in color), 1.0)

    def _numbers(self, points, color):
        """The place of each letter in its word, small, in a corner of the cell. Where two words
        cross, the second number stands in the opposite corner."""
        corners = []
        for spot in map(tuple, np.int32(points)):
            corners.append(((0, 0), (1, 1), (1, 0), (0, 1))[self.taken[spot] % 4])
            self.taken[spot] += 1

        def draw(mask, pts):
            for i, ((x, y), (right, low)) in enumerate(zip(pts, corners), start=1):
                shape = self.figure(i)
                h, w = shape.shape
                x0, y0 = (max(0, int(v + (.47 * CELL - size if far else -.47 * CELL)))
                          for v, size, far in ((x, w, right), (y, h, low)))
                place = mask[y0:y0 + h, x0:x0 + w]
                cv.max(place, shape[:place.shape[0], :place.shape[1]], dst=place)
        self._paint(draw, points, tuple(.45 * v for v in color), 1.0)


# ---------- 3. projection onto the photo ----------
def paper_light(photo):
    """How bright is the paper around every place? In a copy that is 12 times smaller, the
    brightest of the places around: a letter is much smaller than that."""
    h, w = photo.shape[:2]
    small = cv.resize(photo, (max(1, w // 12), max(1, h // 12)), interpolation=cv.INTER_AREA)
    light = cv.dilate(cv.cvtColor(small, cv.COLOR_BGR2GRAY), np.ones((5, 5), np.uint8))
    return cv.GaussianBlur(light, (0, 0), 1.6)


def dye(photo, ink):
    """photo * ink (in place): white paper takes the colour of the ink, a black letter stays
    black. The ink of a highlighter shines, so where the paper lies in the shade it is first
    made brighter under the ink, up to GLOW (at most twice as bright)."""
    light = paper_light(photo)
    if light.min() < GLOW:
        more = np.uint8(127 * np.clip(GLOW / np.maximum(np.arange(256), 1) - 1, 0, 1))      # for every brightness
        more = cv.resize(cv.LUT(light, more), photo.shape[1::-1], interpolation=cv.INTER_LINEAR)
        more = cv.multiply(more, ink[..., 3], scale=1 / 255) + 128                          # 128 means: as it is
        cv.multiply(photo, cv.cvtColor(more, cv.COLOR_GRAY2BGR), dst=photo, scale=1 / 128)
    passes = cv.bitwise_not(cv.cvtColor(ink, cv.COLOR_BGRA2BGR))
    cv.multiply(photo, passes, dst=photo, scale=1 / 255)


def project(frame, canvas, quad, rows, cols, covered=None):
    """Put the canvas onto the frame (in place) through the homography grid -> image. Cells
    under a hand stay free. Returns the opacity of the whole frame, or None if nothing is drawn.
    The layer may also be larger: with 2 * CELL px for a cell it stays sharp in a large window."""
    layer = canvas.layer
    if layer is None:
        return None
    k = layer.shape[0] / (rows * CELL + 2 * MARGIN)
    if covered is not None and covered.any():
        layer, corner = layer.copy(), np.int32(np.round(k * (cell_corners(rows, cols, canvas.bend) + MARGIN)))
        for r, c in np.argwhere(covered):
            cell = np.int32([corner[r, c], corner[r, c + 1], corner[r + 1, c + 1], corner[r + 1, c]])
            cv.fillConvexPoly(layer, cell, (0, 0, 0, 0))
    height, width = layer.shape[:2]
    H = cv.getPerspectiveTransform(np.float32(k * (rect(rows, cols) + MARGIN)), np.float32(quad))    # [L2/3 · cell 12]
    outline = transform([[0, 0], [width, 0], [width, height], [0, height]], H)
    # warp only the part of the frame that holds the paper: much faster than the whole frame
    h, w = frame.shape[:2]
    x0, y0 = np.maximum(np.floor(outline.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(outline.max(axis=0)).astype(int) + 1, (w, h))
    if x1 <= x0 or y1 <= y0:
        return None
    H = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ H
    warped = cv.warpPerspective(layer, H, (int(x1 - x0), int(y1 - y0)))             # [L2/3 · cell 12]
    part = frame[y0:y1, x0:x1]
    if canvas.ink:
        dye(part, warped)
    else:
        # photo * (1 - opacity) + colour * opacity for every pixel  [L6 · cell 99-102]
        colour, clear = cv.cvtColor(warped, cv.COLOR_BGRA2BGR), cv.cvtColor(255 - warped[..., 3], cv.COLOR_GRAY2BGR)
        cv.add(cv.multiply(part, clear, scale=1 / 255), colour, dst=part)
    opacity = np.zeros((h, w), np.uint8)
    opacity[y0:y1, x0:x1] = warped[..., 3]
    return opacity


def outline(rows, cols, bend=None):
    """The border of the grid in grid coordinates; it follows bent paper."""
    p = cell_corners(rows, cols, bend)
    return np.concatenate([p[0], p[1:, -1], p[-1, -2::-1], p[-2:0:-1, 0]])


def brackets(view, quad, rows, cols, bend, color, gap=.34):
    """Four corners around the grid: the machine has got it. gap: from the grid to them, in cells."""
    H = cv.getPerspectiveTransform(rect(rows, cols), np.float32(quad))              # [L2/3 · cell 12]
    p, long, wide = cell_corners(rows, cols, bend), .95, .15 - gap
    for corner, beside, below in ((p[0, 0], p[0, 1], p[1, 0]), (p[0, -1], p[1, -1], p[0, -2]),
                                  (p[-1, -1], p[-1, -2], p[-2, -1]), (p[-1, 0], p[-2, 0], p[-1, 1])):
        shape = [corner + x * (beside - corner) + y * (below - corner) for x, y in (
            (-gap, -gap), (long, -gap), (long, wide), (wide, wide), (wide, long), (-gap, long))]
        cv.fillPoly(view, [np.int32(np.round(16 * transform(np.float32(shape), H)))], color, cv.LINE_AA, 4)


# ---------- 4. smoothing of the pose ----------
class Smoother:
    """Exponential smoothing of the 4 corners: strong for small moves (jitter of a still
    paper), none for fast moves (the lines must not lag behind)."""
    SLOW, FAST_PX = 0.25, 6.0

    def __init__(self):
        self.quad = None

    def update(self, quad):
        quad = np.float32(quad)
        if self.quad is None:
            self.quad = quad.copy()
        else:
            move = float(np.linalg.norm(quad - self.quad, axis=1).max())
            a = min(1.0, self.SLOW + move / self.FAST_PX)
            self.quad = self.quad + a * (quad - self.quad)
        return self.quad

    def reset(self):
        self.quad = None


# ---------- 5. text ----------
def split_arabic(text):
    """'كتاب x2' -> ('كتاب', ' x2'): the Arabic letters at the start, and the rest."""
    i = 0
    while i < len(text) and "\u0600" <= text[i] <= "\u06ff":
        i += 1
    return text[:i], text[i:]


def text_width(text, scale):
    word, rest = split_arabic(text)
    width = cv.getTextSize(rest, FONT, scale, 1)[0][0] if rest else 0
    if word:
        width += arabic.word_image(word, int(50 * scale)).shape[1] + 4
    return width


def put_text(view, text, org, scale, color, thick=1):
    """cv.putText, but an Arabic word at the start is drawn from stored letter pictures (B1:
    putText has no Arabic letters). Arabic runs from right to left, so the rest of the text
    ('x2', '?') stands on the left of the word."""
    word, rest = split_arabic(text)
    x, y = org
    if rest:
        cv.putText(view, rest, (x, y), FONT, scale, color, thick, cv.LINE_AA)
        x += cv.getTextSize(rest, FONT, scale, 1)[0][0] + 4
    if word:
        img = arabic.word_image(word, int(50 * scale))
        h, w = img.shape
        top, right = y - int(.72 * h), min(x + w, view.shape[1])
        if top >= 0 and x < right and top + h <= view.shape[0]:
            part, a = view[top:top + h, x:right], np.float32(img[:, :right - x, None]) / 255
            part[:] = np.float32(color) * a + part * (1 - a)


def pill(view, x, y, w, h, color):
    """A filled box with round ends: a thick line."""
    r = h // 2
    cv.line(view, (x + r, y + r), (x + w - r, y + r), color, h, cv.LINE_AA)


# ---------- 6. status bar ----------
def word_chips(tracker, words, shown=None):
    """(text, colour, found) for every word. Found: its line colour; with doubt: '?' at the end;
    at several places: 'x2', or '1/2' where the key n changes the path. `found` is None while
    the sheet has not been read: then nobody knows yet."""
    chips = []
    for word, color in zip(words, palette(len(words))):
        hits = tracker.hits.get(word, []) if tracker.state == TRACK else None
        text = word
        if hits:
            text += "?" if hits[0][1] else ""
            if len(hits) > 1:
                text += f" {shown.get(word, 0) % len(hits) + 1}/{len(hits)}" if shown is not None else f" x{len(hits)}"
        chips.append((text, color, None if hits is None else bool(hits)))
    return chips


def title(tracker):
    """Text next to the state: what is happening, and the size of the grid."""
    if tracker.quad is None or tracker.state in (SEARCH, LOST):
        return "Show the whole grid to the camera"
    text = f"Grid {tracker.rows}x{tracker.cols}"
    if tracker.state == READ:
        text += "   reading the letters"
    elif tracker.state == TRACK and tracker.count.min() < VOTES:
        text += f"   votes {int(tracker.count.min())}/{VOTES}"
    return text


class StatusBar:
    """State, grid size and FPS at the top; the words at the bottom, or under the state when
    the grid itself is at the bottom of the frame."""
    ROW, SCALE, TOP = 34, .55, 38

    def __init__(self):
        self.key = self.band = None
        self.low = True                          # words at the bottom

    def words(self, chips, width):
        """Picture of the word list: FOUND 8/9 and NOT FOUND, wrapped to the width."""
        if (chips, width) == self.key:
            return self.band                     # same text as in the last frame
        self.key = chips, width
        found, missing = [c for c in chips if c[2]], [c for c in chips if c[2] is False]
        waiting = [c for c in chips if c[2] is None]
        rows = [(f"FOUND {len(found)}/{len(chips)}", found), ("NOT FOUND", missing), ("WORDS", waiting)]
        left, places, line = 150, [], 0
        rows = [r for r in rows if r[1]] if waiting or found else rows[:2]
        for label, group in rows:
            places.append((14, line, 0, label, None, None))
            x = left
            for text, color, state in group:
                w = text_width(text, self.SCALE) + 24
                if x > left and x + w > width - 10:
                    x, line = left, line + 1
                places.append((x, line, w, text, color, state))
                x += w + 8
            line += 1
        band = np.full((line * self.ROW + 6, width, 3), NAVY, np.uint8)
        for x, line, w, text, color, state in places:
            y = line * self.ROW + 6
            if color is None:
                put_text(band, text, (x, y + 19), self.SCALE, WHITE, 2)
                continue
            if state is False:
                pill(band, x, y, w, 28, RED)
                pill(band, x + 2, y + 2, w - 4, 24, GREY)
            else:
                pill(band, x, y, w, 28, color if state else GREY)
            light = state and .11 * color[0] + .59 * color[1] + .30 * color[2] > 170
            put_text(band, text, (x + 12, y + 19), self.SCALE, NAVY if light else WHITE)
        self.band = band
        return band

    def draw(self, view, tracker, chips, fps, quad=None):
        """Returns (y, height) of the word list."""
        h, w = view.shape[:2]
        band = self.words(chips, w)
        size = band.shape[0]
        if quad is not None:
            # how many px of the grid would be hidden at the bottom, and at the top? The words
            # move only when the other side is clearly better, so they do not jump around
            below = quad[:, 1].max() - (h - size)
            above = self.TOP + size - quad[:, 1].min()
            if (below if self.low else above) > max(0, (above if self.low else below)) + 20:
                self.low = not self.low
        y = max(0, h - size) if self.low else self.TOP
        view[y:y + size] = band[:h - y]
        top = view[:self.TOP]
        top[:] = cv.addWeighted(top, .25, np.full_like(top, NAVY), .75, 0)          # [L6 · cell 99-102]
        width = cv.getTextSize(tracker.state, FONT, .6, 2)[0][0] + 28
        pill(view, 8, 5, width, 28, STATE_COLORS[tracker.state])
        put_text(view, tracker.state, (22, 25), .6, WHITE, 2)
        put_text(view, title(tracker), (width + 22, 25), .6, WHITE)
        text = f"FPS {fps:.0f}"
        put_text(view, text, (w - text_width(text, .6) - 16, 25), .6, WHITE, 2)
        return y, size


def debug_panel(view, tracker, ms, draw_ms, bottom):
    """Time of every stage and quality of the pose, above the word list."""
    lines = [f"Read {ms.get('read', 0):.1f} ms   |   Track {ms.get('track', 0):.1f} ms   |   Draw {draw_ms:.1f} ms"]
    if tracker.quad is not None and tracker.state != LOST:
        rate = 100 * tracker.detections / max(1, tracker.frames)
        lines.append(f"Cell {tracker.cell_px():.0f} px   |   Tilt {tracker.tilt_deg():.0f} deg   |   "
                     f"Error {tracker.error:.1f} px   |   Detect {rate:.1f}%"
                     + ("   |   Bent paper" if tracker.bend is not None else ""))
    width = max(cv.getTextSize(t, FONT, 1, 1)[0][0] for t in lines)
    scale = min(.5, (view.shape[1] - 42) / max(1, width))
    size = 24 * len(lines) + 8
    box = view[bottom - size - 4:bottom - 4, 8:30 + int(width * scale)]
    box[:] = box // 4                                       # dark, but the photo stays visible
    for i, t in enumerate(lines):
        cv.putText(view, t, (18, bottom - size + 14 + i * 24), FONT, scale, WHITE, 1, cv.LINE_AA)


# ---------- 7. everything together ----------
class Overlay:
    def __init__(self, words, ink=False):
        self.words, self.canvas, self.smoother, self.bar = words, Canvas(ink), Smoother(), StatusBar()
        self.quad = None                         # smoothed corners used for drawing
        self.chosen = {}                         # B2: {word: number of the path that is shown}

    def next_path(self, tracker):
        """Key n: show the next path of every word that has several (B2)."""
        if tracker.state == TRACK and tracker.free_path:
            for word, hits in tracker.hits.items():
                if len(hits) > 1:
                    self.chosen[word] = (self.chosen.get(word, 0) + 1) % len(hits)

    def shown_hits(self, tracker):
        """Straight words: every place where the word appears. Free paths: the chosen one."""
        if not tracker.free_path:
            return tracker.hits
        return {word: [hits[self.chosen.get(word, 0) % len(hits)]]
                for word, hits in tracker.hits.items() if hits}

    def follow(self, tracker):
        """The smoothed corners of the paper in this frame, or None while there is no paper."""
        if tracker.quad is None or tracker.state in (SEARCH, LOST):
            self.smoother.reset()
            self.quad = None
        else:
            self.quad = self.smoother.update(tracker.quad)
        if tracker.state in (SEARCH, LOCK, READ):
            self.chosen.clear()
        return self.quad

    def lines(self, view, tracker):
        """Draw the lines and the border of the grid onto view (in place)."""
        quad, rows, cols = self.follow(tracker), tracker.rows, tracker.cols
        if quad is None:
            return
        if tracker.state == TRACK:
            self.canvas.update(rows, cols, tracker.turn, self.shown_hits(tracker), self.words, tracker.bend,
                               tracker.free_path)
            project(view, self.canvas, quad, rows, cols, tracker.covered)
        H = cv.getPerspectiveTransform(rect(rows, cols), np.float32(quad))          # [L2/3 · cell 12]
        border = np.int32(np.round(transform(outline(rows, cols, tracker.bend), H)))
        cv.polylines(view, [border], True, (0, 200, 0), 2, cv.LINE_AA)              # [L6 · cell 86]

    def draw(self, frame, tracker, fps=0.0, debug=False, ms=None):
        start = time.perf_counter()
        view = frame.copy()
        self.lines(view, tracker)
        chips = word_chips(tracker, self.words, self.chosen if tracker.free_path else None)
        y, size = self.bar.draw(view, tracker, chips, fps, self.quad)
        self.ms = (time.perf_counter() - start) * 1000
        if debug:
            debug_panel(view, tracker, ms or {}, self.ms, y if self.bar.low else view.shape[0])
        return view
