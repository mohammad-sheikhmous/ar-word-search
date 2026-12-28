"""The sheet on the cover: printed once, then projected anew for every picture, as the program does it
with its lines. So the strokes stay on their letters however the sheet tilts, and a click on the
screen can be led back to a letter with the inverse matrix."""
import cv2 as cv
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPen

from ar_wordsearch.overlay import add_ink

from . import maker, sheet_print, theme
from .texts import tr

SIZE = 9                                     # letters in a row
WIDTH, HEIGHT = 900, 1150                    # px of the printed sheet
LEFT, TOP, SIDE = 62, 172, 776               # its grid
SEEDS = {"ar": 5, "en": 5}                   # places that look good
PAPER, FAR = 252, 2.4                        # brightness of the paper; distance of the camera in sheet heights


class CoverSheet:
    """words: {name: word}. Each word has the colour of its page."""

    def __init__(self, words, language):
        sheet = maker.make(words.values(), SIZE, "medium", seed=SEEDS[language])
        self.letters, self.paths = [list(line) for line in sheet.letters], {}
        for name, word in words.items():
            self.paths[name] = sheet.places[maker.clean(word)]
            for (r, c), letter in zip(self.paths[name], word):
                self.letters[r][c] = letter                       # ة again, where the sheet has ه
        self.lines = {name: np.array([self._middle(path[0]), self._middle(path[-1])]) for name, path in self.paths.items()}
        self.print = self._print()
        self.page, self.drawn = self.print.copy(), {}
        self.corners = np.zeros((4, 2), np.float32)

    def _middle(self, cell):
        step = SIDE / SIZE
        return LEFT + (cell[1] + .5) * step, TOP + (cell[0] + .5) * step

    def _print(self):
        """Letters, frame and title in black on white."""
        image = QImage(WIDTH, HEIGHT, QImage.Format_RGB32)
        image.fill(theme.QColor(PAPER, PAPER, PAPER))
        p = QPainter(image)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        theme.write(p, QRectF(0, 34, WIDTH, 120), tr("make.title_text"), 60, theme.BLACK, 700, align=Qt.AlignHCenter)
        p.setPen(QPen(theme.color(theme.BLACK), 9, Qt.SolidLine, Qt.SquareCap, Qt.MiterJoin))
        p.drawRect(QRectF(LEFT, TOP, SIDE, SIDE))
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color(theme.BLACK))
        for r, line in enumerate(self.letters):
            for c, letter in enumerate(line):
                p.drawPath(sheet_print.centred(letter, .55 * SIDE / SIZE, *self._middle((r, c))))
        p.end()
        data = np.frombuffer(image.constBits(), np.uint8).reshape(HEIGHT, image.bytesPerLine() // 4, 4)[:, :WIDTH]
        # the light falls from above: the lower end of the paper is a little darker
        light = 1 - (.16 if theme.is_dark() else .05) * np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
        out = np.uint8(data * light)
        out[..., 3] = 255                                         # darker, but not transparent
        return out

    def mark(self, grown, strong=None):
        """Draw the strokes. grown: {name: 0..1}, how far each one is. strong: {name: 0..1}, how much ink.
        Only the places of the strokes that have changed are done again: the sheet flies meanwhile."""
        state = {name: (round(max(0, grown.get(name, 0)), 2), round((strong or {}).get(name, 1), 2)) for name in self.paths}
        changed = [name for name in self.paths if state[name] != self.drawn.get(name, (0, 1))]
        self.drawn, thick = state, round(.66 * SIDE / SIZE)
        places = {name: (np.int32(line.min(axis=0)) - thick, np.int32(line.max(axis=0)) + thick)
                  for name, line in self.lines.items()}
        for here in changed:
            low, high = places[here]
            ink = np.zeros((*(high - low)[::-1], 4), np.uint8)
            for name, (length, strength) in state.items():
                first, last = np.maximum(low, places[name][0]), np.minimum(high, places[name][1])
                if length == 0 or (first >= last).any():
                    continue                                                      # it is not in this place
                part = ink[first[1] - low[1]:last[1] - low[1], first[0] - low[0]:last[0] - low[0]]
                (a, b), mask = self.lines[name], np.zeros(part.shape[:2], np.uint8)
                ends = np.int32(np.round((a, a + (b - a) * length))) - first
                cv.line(mask, *map(tuple, ends.tolist()), 255, thick, cv.LINE_AA)
                hue = theme.page_hue(name)
                add_ink(part, mask, [255 - strength * (255 - v) for v in (hue.blue(), hue.green(), hue.red())])
            ink[..., 3] = 0                                                       # the paper stays opaque
            place = np.s_[low[1]:high[1], low[0]:high[0]]
            self.page[place] = cv.multiply(self.print[place], cv.bitwise_not(ink), scale=1 / 255)     # see overlay.dye

    def show(self, size, middle, height, angles, desk):
        """The picture (BGRA) of the sheet on the desk. size: (w, h) of the picture; middle, height: where
        the sheet lies in it and how high it is, in px; angles: around x, y and z in degrees."""
        self.corners = project_corners(middle, height, angles)
        out = self._desk(size, height, desk)
        page = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
        self.H = cv.getPerspectiveTransform(page, self.corners)                    # [L2/3 · cell 12]
        cv.warpPerspective(self.page, self.H, size, dst=out, flags=cv.INTER_LINEAR, borderMode=cv.BORDER_TRANSPARENT)
        edge = np.int32(np.round(self.corners * 16)).reshape(-1, 1, 2)             # smooth edges
        cv.polylines(out, [edge], True, (PAPER - 14, PAPER - 14, PAPER - 14, 255), 1, cv.LINE_AA, 4)
        return out

    def _desk(self, size, height, desk):
        """The desk with two shadows: a wide one, and a narrow one where the paper is near. All is made
        in a picture that is 6 times smaller and then enlarged: a shadow has no fine parts."""
        k, (w, h) = 6, size
        dark = np.zeros((h // k + 1, w // k + 1), np.float32)
        for shift, blur, strength in (((.022, .05), .036, .34), ((.004, .009), .007, .2)):
            one = np.zeros_like(dark)
            cv.fillConvexPoly(one, np.int32(np.round((self.corners + np.float32(shift) * height) / k)), strength, cv.LINE_AA)
            dark = cv.max(dark, cv.GaussianBlur(one, (0, 0), blur * height / k))
        small = np.uint8((1 - dark)[..., None] * np.float32((*desk, 255)))
        small[..., 3] = 255
        return cv.resize(small, size, interpolation=cv.INTER_LINEAR)

    def name_at(self, x, y):
        """The word under a point of the picture, or ""."""
        inside = cv.perspectiveTransform(np.float32([[[x, y]]]), np.linalg.inv(self.H))[0, 0]      # [L2/3 · cell 12]
        step = SIDE / SIZE
        for name, path in self.paths.items():
            if any(np.hypot(*(inside - self._middle(cell))) < .56 * step for cell in path):
                return name
        return ""


def project_corners(middle, height, angles):
    """The corners of a sheet that is turned in space, seen by a pinhole camera."""
    x, y, z = np.radians(angles)
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    a = WIDTH / HEIGHT / 2
    points = np.array([[-a, -.5, 0], [a, -.5, 0], [a, .5, 0], [-a, .5, 0]]) @ (Ry @ Rx @ Rz).T + (0, 0, FAR)
    return np.float32(FAR * points[:, :2] / points[:, 2:] * height + middle)
