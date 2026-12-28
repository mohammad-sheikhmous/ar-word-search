"""The stage: one picture as large as it fits, and things painted over it. Around a photo are empty
cells; a sheet to play on lies like paper on the desk. Two pictures, before and after, stand side by
side when there is room, else a line divides them."""
from functools import lru_cache

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .texts import tr
from .theme import SLIT
from .widgets import Painted, right_to_left, slide

MOSAIC = 26                                 # px of a picture that is hidden behind one large pixel
DROP = 15                                   # px: the light comes from above, so the shadow lies lower


def to_image(picture):
    """A picture of OpenCV (BGR) as a QImage with its own memory."""
    h, w = picture.shape[:2]
    return QImage(picture.tobytes(), w, h, 3 * w, QImage.Format_BGR888).convertToFormat(QImage.Format_RGB32)


@lru_cache(maxsize=6)
def paper_shadow(w, h, blur=15, strength=.42):
    """The soft shadow of a sheet of w x h px; the picture is 3 * blur px larger on every side."""
    k, pad = 4, 3 * blur                    # blurred in a small copy: nobody sees the difference
    mask = np.zeros(((h + 2 * pad) // k, (w + 2 * pad) // k), np.float32)
    mask[pad // k:(pad + h) // k, pad // k:(pad + w) // k] = strength
    mask = cv.resize(cv.GaussianBlur(mask, (0, 0), blur / k), (w + 2 * pad, h + 2 * pad), interpolation=cv.INTER_LINEAR)
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[..., 3] = np.uint8(255 * mask)
    return QImage(out.tobytes(), w + 2 * pad, h + 2 * pad, 4 * (w + 2 * pad), QImage.Format_ARGB32_Premultiplied).copy()


@lru_cache(maxsize=16)
def _cells(ground, cell, size=34):
    out = QPixmap(size, size)
    out.fill(QColor(ground))
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    theme.block(p, QRectF(2, 2, size - 4, size - 4), QColor(cell), 6)
    p.end()
    return out


def empty_cells():
    """The pattern of the free places: cells without letters."""
    return _cells(theme.color("stage").name(), theme.color("stage_cell").name())


class Stage(Painted, QWidget):
    """layers: functions f(painter, stage) that draw over the picture. They get their places on the
    screen from place(x, y), with x and y in px of the picture (or of the frame behind it)."""
    resized = Signal(int, int)              # room for the picture, in px of the screen
    clicked = Signal(float, float)          # a click on the picture, in px of the picture
    pressed = Signal(float, float)          # draws = True: pressing, moving and releasing the mouse
    moved = Signal(float, float)
    released = Signal()
    MARGIN, CAPTION = 18, 32                # px: desk above a sheet of paper; for "before" under a picture

    def __init__(self, draws=False, zooms=False, paper=False):
        super().__init__()
        self.draws, self.zooms, self.paper = draws, zooms, paper
        self.image = self.before = None
        self.unit, self.origin = 1.0, (0.0, 0.0)   # px of the image for one px of the frame; its corner in the frame
        self.zoom, self.shift, self.split = 1.0, QPointF(), .5
        self.twin = False                   # before and after side by side
        self.old, self.fading, self.light = None, 0.0, 0.0           # the picture that fades away; a flash
        self.message = None                 # (icon, title, text) while there is no picture
        self.veil = False                   # the game: the sheet stays unreadable until it starts
        self.layers, self.scaled = [], None
        self.hold = self.start = self.held = None    # "split", "pan" or "draw"; the mouse and `shift` when it began
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)       # it gets all the room
        self.setAttribute(Qt.WA_OpaquePaintEvent)                              # the desk below is not painted again
        self.setMouseTracking(True)

    # ---------- content ----------
    def set_image(self, image, unit=1.0, before=None, keep=True, origin=(0.0, 0.0)):
        """before: the same picture one step earlier, for the comparison. keep: zoom and place stay.
        unit, origin: which part of the frame the image is, see engine.Shot."""
        self.image, self.unit, self.origin, self.before, self.scaled = image, unit, origin, before, None
        self.twin = self.twin and before is not None
        if not keep:
            self.zoom, self.shift = 1.0, QPointF()
        self.update()

    def clear(self, icon="", title="", text=""):
        """No picture, but a message in its place."""
        self.image = self.before = self.scaled = self.old = None
        self.message, self.twin = (icon, title, text) if title else None, False
        self.update()

    def soften(self, ms=200):
        """What is shown now fades away over what comes next."""
        if self.isVisible():
            self.old, self.fading = self.grab(), 1.0
            slide(self, self._fade, 1.0, 0.0, ms)

    def _fade(self, value):
        self.fading = value
        if value == 0:
            self.old = None
        self.update()

    def flash(self):
        """The light of a camera: a picture was saved."""
        slide(self, self._flash, .85, 0.0, 320)

    def _flash(self, value):
        self.light = value
        self.update()

    # ---------- places ----------
    def room(self):
        """(width, height) for the picture in px of the window."""
        return (self.width() - 2 * self.MARGIN, self.height() - self.MARGIN) if self.paper else (self.width(), self.height())

    def pixels(self):
        """The same in px of the screen, for the engine."""
        return tuple(round(v * self.devicePixelRatioF()) for v in self.room())

    def port(self, before=False):
        """The part of the stage for the picture: all of it, or one half when there are two. The picture
        before stands on the side where a line starts."""
        if not self.twin:
            return QRectF(self.rect())
        half = (self.width() - SLIT) / 2
        return QRectF(0 if before != right_to_left(self) else half + SLIT, 0, half, self.height() - self.CAPTION)

    def side_by_side(self, a, b):
        """Is more to be seen of two pictures side by side than of one alone?"""
        def shown(image, wide, high):
            return image.width() * image.height() * min(wide / image.width(), high / image.height()) ** 2
        half, high = (self.width() - SLIT) / 2, self.height() - self.CAPTION
        return shown(a, half, high) + shown(b, half, high) > shown(b, self.width(), self.height())

    def area(self, before=False):
        """Where the picture lies in the widget."""
        ratio, image, port = self.devicePixelRatioF(), self.before if before else self.image, self.port(before)
        w, h = image.width() / ratio, image.height() / ratio
        room_w, room_h = (port.width(), port.height()) if self.twin else self.room()
        k = min(room_w / w, room_h / h) * self.zoom
        if abs(k - 1) < .012:
            k = 1.0                          # the engine made it in the right size: no scaling at all
        x, y = port.center().x() - w * k / 2 + self.shift.x(), port.center().y() - h * k / 2 + self.shift.y()
        if self.paper and h * k > .97 * room_h:
            y = self.height() - h * k        # a high sheet runs out of the window at the bottom
        return QRectF(round(x), round(y), w * k, h * k)

    def factor(self):
        """px of the screen for one px of the frame."""
        return self.area().width() / self.image.width() * self.unit

    def place(self, x, y):
        area, k = self.area(), self.factor()
        return QPointF(area.x() + (x - self.origin[0]) * k, area.y() + (y - self.origin[1]) * k)

    def point(self, pos):
        """The other way: a place in the widget -> (x, y) in the frame."""
        if self.twin and self.port(True).contains(pos):           # the same place in the picture beside it
            pos = pos + self.port().topLeft() - self.port(True).topLeft()
        area, k = self.area(), self.factor()
        return (pos.x() - area.x()) / k + self.origin[0], (pos.y() - area.y()) / k + self.origin[1]

    # ---------- painting ----------
    def paint(self, p):
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setRenderHint(QPainter.SmoothPixmapTransform, False)
        if self.paper or self.twin:
            p.fillRect(self.rect(), theme.color("desk" if self.paper else "stage"))
        elif self.image is None or not self.area().contains(QRectF(self.rect())):
            p.fillRect(self.rect(), QBrush(empty_cells()))
        if self.image is None:
            self._paint_message(p)
        elif self.twin:
            self._paint_twins(p)
        else:
            area = self.area()
            if self.paper:
                shadow = paper_shadow(round(area.width()), round(area.height()))
                p.drawImage(QPointF(area.x() - (shadow.width() - area.width()) / 2,
                                    area.y() - (shadow.height() - area.height()) / 2 + DROP), shadow)
            self._paint_image(p, self.image, area)
            if self.before is not None:
                self._paint_before(p, area)
            p.setRenderHint(QPainter.Antialiasing)
            self._paint_layers(p)
        if self.old is not None:
            p.setOpacity(self.fading)
            p.drawPixmap(0, 0, self.old)
            p.setOpacity(1.0)
        if self.light > 0:
            p.fillRect(self.rect(), theme.color(theme.WHITE, self.light))
        if not self.paper:
            self._paint_corners(p)

    def _paint_layers(self, p):
        for paint in self.layers:
            p.save()
            paint(p, self)
            p.restore()

    def _paint_twins(self, p):
        """Before and after, and between them an arrow."""
        for before, image in ((True, self.before), (False, self.image)):
            port = self.port(before)
            p.save()
            p.setClipRect(port)
            self._paint_image(p, image, self.area(before))
            if not before:
                p.setRenderHint(QPainter.Antialiasing)
                self._paint_layers(p)
            p.restore()
            p.setRenderHint(QPainter.Antialiasing)
            theme.write(p, QRectF(port.left(), port.bottom(), port.width(), self.CAPTION),
                        tr("view.before" if before else "view.after"), 14, "ink", 500, align=Qt.AlignHCenter)
        middle = QPointF(max(self.port().left(), self.port(True).left()) - SLIT / 2, self.port().center().y())
        theme.block(p, QRectF(middle.x() - 17, middle.y() - 17, 34, 34), "hue", 10)
        theme.icon(p, "back" if right_to_left(self) else "next", middle, 18, theme.BLACK)

    def _tag(self, p, x, y, name, ends=False):
        """A small black block with "before" or "after". ends: x is its right side."""
        text = tr("view." + name)
        width = theme.advance(text, 14, 600) + 20
        box = QRectF(x - width if ends else x, y, width, 30)
        theme.block(p, box, theme.BLACK, 8)
        theme.write(p, box, text, 14, theme.WHITE, 500, align=Qt.AlignHCenter)

    def _paint_image(self, p, image, area):
        if self.veil:                        # the sheet in a few large pixels: nobody can read it
            small = image.scaled(max(1, image.width() // MOSAIC), max(1, image.height() // MOSAIC),
                                 Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            p.drawImage(area, small)
            return
        k = area.width() * self.devicePixelRatioF() / image.width()
        if k == 1:
            p.drawImage(area.topLeft(), image)
        elif k < 1:                          # shrinking well is slow, so it is done only once
            size = tuple(round(v * self.devicePixelRatioF()) for v in (area.width(), area.height()))
            key = image.cacheKey(), size
            if self.scaled is None or key not in self.scaled:
                copy = image.scaled(*size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                copy.setDevicePixelRatio(self.devicePixelRatioF())
                self.scaled = {**(self.scaled or {}), key: copy} if len(self.scaled or {}) < 2 else {key: copy}
            p.drawImage(area.topLeft(), self.scaled[key])
        else:                                # far enlarged, the single pixels should be seen
            p.setRenderHint(QPainter.SmoothPixmapTransform, k < 3)
            p.drawImage(area, image)

    def _paint_before(self, p, area):
        """Left of the line (right of it in Arabic) the picture as it was before."""
        shown = area.intersected(QRectF(self.rect()))
        x = shown.left() + shown.width() * self.split
        rtl = right_to_left(self)
        p.save()
        p.setClipRect(QRectF(x, 0, self.width(), self.height()) if rtl else QRectF(0, 0, x, self.height()))
        self._paint_image(p, self.before, area)
        p.restore()
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(QRectF(x - 2, shown.top(), 4, shown.height()), theme.color("hue"))
        middle = QPointF(x, shown.center().y())
        theme.block(p, QRectF(middle.x() - 23, middle.y() - 19, 46, 38), "hue")
        theme.icon(p, "left", middle - QPointF(10, 0), 15, theme.BLACK)
        theme.icon(p, "right", middle + QPointF(10, 0), 15, theme.BLACK)
        for name, left in (("before", not rtl), ("after", rtl)):
            self._tag(p, x - 8 if left else x + 8, shown.bottom() - 40, name, left)

    def _paint_message(self, p):
        if not self.message:
            return
        p.setRenderHint(QPainter.Antialiasing)
        icon, title, text = self.message
        middle = QRectF(self.rect()).center()
        theme.icon(p, icon, middle - QPointF(0, 56), 44, "ink")
        theme.write(p, QRectF(20, middle.y() - 18, self.width() - 40, 44), title, 21, "ink", 600, align=Qt.AlignHCenter)
        theme.write(p, QRectF(20, middle.y() + 24, self.width() - 40, 30), text, 16, "ink", 500, align=Qt.AlignHCenter)

    def notice(self, p, box, icon, text):
        """A sentence on a dark block, with an icon on the colour of the page."""
        theme.block(p, box, theme.BLACK)
        rtl = right_to_left(self)
        head = QRectF(box.right() - box.height() if rtl else box.left(), box.top(), box.height(), box.height())
        theme.block(p, head.adjusted(5, 5, -5, -5), "hue", 8)
        theme.icon(p, icon, head.center(), 20, theme.BLACK)
        rest = box.adjusted(14, 0, -5 - box.height(), 0) if rtl else box.adjusted(5 + box.height(), 0, -14, 0)
        text = QFontMetricsF(theme.font(16, 500)).elidedText(text, Qt.ElideRight, rest.width() + 4)
        theme.write(p, rest, text, 16, theme.WHITE, 500)

    def _paint_corners(self, p):
        """Round corners: the colour of the desk over the four edges (clipping would slow a video)."""
        p.setRenderHint(QPainter.Antialiasing)
        outside = QPainterPath()
        outside.addRect(QRectF(self.rect()))
        p.fillPath(outside.subtracted(theme.rounded(self.rect())), theme.color("desk"))

    # ---------- mouse ----------
    def _near_split(self, pos):
        if self.before is None or self.twin:
            return False
        shown = self.area().intersected(QRectF(self.rect()))
        return abs(pos.x() - shown.left() - shown.width() * self.split) < 22

    def mousePressEvent(self, event):
        if self.image is None or event.button() != Qt.LeftButton:
            return
        self.start = event.position()
        if self._near_split(self.start):
            self.hold = "split"
        elif self.draws:
            self.hold = "draw"
            self.pressed.emit(*self.point(self.start))
        elif self.zooms:
            self.hold, self.held = "pan", QPointF(self.shift)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self.image is None:
            return
        if self.hold == "split":
            shown = self.area().intersected(QRectF(self.rect()))
            self.split = min(1.0, max(0.0, (pos.x() - shown.left()) / shown.width()))
            self.update()
        elif self.hold == "draw":
            self.moved.emit(*self.point(pos))
        elif self.hold == "pan" and self.zoom > 1:
            self.shift = self.held + pos - self.start
            self._limit()
            self.update()
        self.setCursor(Qt.SplitHCursor if self.hold == "split" or self._near_split(pos) else
                       Qt.CrossCursor if self.draws else
                       Qt.OpenHandCursor if self.zooms and self.zoom > 1 else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self.image is None or not self.hold:
            return
        hold, self.hold = self.hold, None
        if hold == "draw":
            self.released.emit()
        elif hold == "pan" and (event.position() - self.start).manhattanLength() < 5:
            self.clicked.emit(*self.point(event.position()))

    def wheelEvent(self, event):
        if self.zooms and self.image is not None and event.angleDelta().y():
            self.zoom_by(1.25 if event.angleDelta().y() > 0 else .8, event.position())

    def mouseDoubleClickEvent(self, _):
        if self.zooms:
            self.whole()

    def zoom_by(self, factor, around=None):
        """Zoom; the point under the mouse stays where it is."""
        around = around or self.port().center()
        if self.twin and self.port(True).contains(around):
            around = around + self.port().topLeft() - self.port(True).topLeft()
        x, y = self.point(around)
        self.zoom = min(16.0, max(1.0, self.zoom * factor))
        self.shift += around - self.place(x, y)
        self._limit()
        self.update()

    def whole(self):
        self.zoom, self.shift = 1.0, QPointF()
        self.update()

    def _limit(self):
        """The picture cannot be pushed out of the stage."""
        area, port = self.area(), self.port()
        for size, room, get, set_ in ((area.width(), port.width(), self.shift.x, self.shift.setX),
                                      (area.height(), port.height(), self.shift.y, self.shift.setY)):
            free = max(0.0, (size - room) / 2)
            set_(min(free, max(-free, get())))

    def resizeEvent(self, _):
        self.scaled = None
        self.resized.emit(*self.pixels())
