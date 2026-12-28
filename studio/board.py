"""The sheet as the machine reads it: over every printed letter lies a dark tile with the letter that
was read. The tiles of a found word have the colour of its ink. The board is drawn in grid coordinates,
like the lines, and then projected onto the photo: so it moves with the paper."""
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath, QTransform

from ar_wordsearch.bent import cell_corners, centers
from ar_wordsearch.grid import CELL
from ar_wordsearch.overlay import MARGIN
from ar_wordsearch.search import unrotate

from . import theme

SLIT = 2                                     # px: from a tile to the edge of its cell


def letter_shape(letter, size, x, y):
    """The outline of a letter. The middle of its ink lies at (x, y)."""
    path = QPainterPath()
    path.addText(0, 0, theme.font(size, 600), letter)
    path.setFillRule(Qt.WindingFill)         # parts of a letter can lie over each other
    middle = path.boundingRect().center()
    return path.translated(x - middle.x(), y - middle.y())


def mask_of(path, wide, high):
    """A shape around (0, 0) in white on black, as OpenCV needs it."""
    out = QImage(wide, high, QImage.Format_Grayscale8)
    out.fill(Qt.black)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(wide / 2, high / 2)
    p.fillPath(path, Qt.white)
    p.end()
    return np.frombuffer(out.constBits(), np.uint8).reshape(high, out.bytesPerLine())[:, :wide].copy()


@lru_cache(maxsize=64)
def figure(number):
    """A small number, for the lines (overlay.Canvas.figure)."""
    high = round(.3 * CELL)
    path = letter_shape(str(number), 1.32 * high, 0, 0)
    return mask_of(path, int(np.ceil(path.boundingRect().width())) + 2, high)


@lru_cache(maxsize=1024)
def tile(letter, marks, fine):
    """The picture of one tile. marks: (colour (BGR), place of the letter in the word or 0) for every
    word that it belongs to. Where two words cross, each of them has one half of the tile."""
    out = QImage(fine * CELL, fine * CELL, QImage.Format_ARGB32_Premultiplied)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(fine, fine)
    area = QRectF(SLIT, SLIT, CELL - 2 * SLIT, CELL - 2 * SLIT)
    theme.block(p, area, theme.bgr(marks[0][0]) if marks else theme.BLACK, 4)
    if len(marks) > 1:
        p.setClipPath(theme.rounded(area, 4))
        p.setBrush(theme.bgr(marks[1][0]))
        p.drawPolygon([area.topRight(), area.bottomRight(), area.bottomLeft()])
        p.setClipping(False)
    p.setBrush(theme.color(theme.BLACK if marks else theme.WHITE))
    if letter != "?":
        p.drawPath(letter_shape(letter, .66 * CELL, CELL / 2, CELL / 2))
    for (_, place), at in zip(marks, (.2, .8)):
        if place:
            p.drawPath(letter_shape(str(place), .24 * CELL, at * CELL, at * CELL))
    p.end()
    return out


class Board:
    """It has a layer like overlay.Canvas, so overlay.project() puts it onto the photo."""
    ink = False                              # a tile covers the paper

    def __init__(self):
        self.key = self.layer = self.bend = self.image = None
        self.tiles = {}                      # {cell: what lies there now}

    def update(self, t, hits, words, colors, numbers=False, fine=1):
        """Lay the tiles that have changed. t: a Tracker or a Solved. numbers: also the place of every
        letter in its word. fine: px of the layer for one px of the grid, 2 for a large window."""
        rows, cols, key = t.rows, t.cols, (t.rows, t.cols, t.turn, fine)
        if key != self.key or t.bend is not self.bend:
            self.key, self.bend, self.tiles = key, t.bend, {}
            w, h = (fine * (n * CELL + 2 * MARGIN) for n in (cols, rows))
            self.layer = np.zeros((h, w, 4), np.uint8)
            self.image = QImage(self.layer.data, w, h, 4 * w, QImage.Format_ARGB32_Premultiplied)      # the same memory
            self.corner, self.middle = (part(rows, cols, t.bend) + MARGIN for part in (cell_corners, centers))
        found = {}
        for word, color in zip(words, colors):
            for path, _ in hits.get(word, []):
                for i, cell in enumerate(path, start=1):
                    found[tuple(cell)] = found.get(tuple(cell), ()) + ((tuple(color), i * numbers),)
        wanted = {(r, c): (letter, found.get((r, c), ())[:2], fine)
                  for r, line in enumerate(t.matrix) for c, letter in enumerate(line)}
        changed = [cell for cell in wanted if wanted[cell] != self.tiles.get(cell)]
        if not changed:
            return
        self.tiles = wanted
        p = QPainter(self.image)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        for cell in changed:
            y, x = unrotate(*cell, t.turn, rows, cols)                        # its place in the detected grid
            (a, b), (d, c) = self.corner[y:y + 2, x:x + 2]
            along, down = (b - a + c - d) / (2 * CELL), (d - a + c - b) / (2 * CELL)          # 1 on flat paper
            mx, my = self.middle[y, x]
            to_grid = QTransform(*(float(fine * v) for v in (*along, *down, mx, my)))
            p.setTransform(QTransform().rotate(-90 * t.turn) * to_grid)       # the letters of a turned sheet
            p.drawImage(QRectF(-CELL / 2, -CELL / 2, CELL, CELL), tile(*wanted[cell]))
        p.end()
