"""Home, the cover: a sheet flies over the desk, and its four words lead into the application."""
import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QAbstractButton, QWidget

from .. import texts, theme
from ..cover import CoverSheet
from ..texts import tr
from ..widgets import Button, Keyed, Painted, Warm, right_to_left, span

ENTRIES = ("solve", "play", "lab", "make")
PALE = .3                                    # strength of the other strokes while one word is chosen
POSE = 27.0, 15.0, -9.0                      # degrees around x, y and z
FLY, DRAW = 1.0, .34                         # seconds until the sheet has landed, and for one stroke
TITLE, ABOUT = (572, 262), 58                # px at 1366 x 697: room of the name; height of the sentence under it


class Entry(Painted, Warm, Keyed, QAbstractButton):
    """A page of the application: a large word. The highlighter runs over it when it is chosen."""

    def __init__(self, name, page):
        super().__init__(page)
        self.name, self.page = name, page
        self.setText(tr("nav." + name))
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.clicked.connect(lambda: page.window_.go(name, self))

    def enterEvent(self, event):
        super().enterEvent(event)
        self.page.light(self.name)

    def cool(self):
        """The mouse has gone: from here to nothing, or already to another word."""
        super().cool()
        if self.page.lit == self.name:
            self.page.light("")

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if self.marked:
            self.page.light(self.name)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self.page.lit == self.name:
            self.page.light("")

    def paint(self, p):
        """The stroke is as long as the one on the sheet is strong."""
        k, size = self.height() / 58, round(32 * self.height() / 58)
        warm = max(self.warm, self.page.lights[self.name] if self.page.lit == self.name else 0.0)
        width = theme.advance(self.text(), size, 700)
        mark = span(self, 0, 46 * k + (width - 6 * k) * warm, 6 * k, 46 * k)
        if warm > .02:
            theme.stroke(p, mark, theme.page_hue(self.name), min(1.0, 3 * warm))
        name = span(self, 20 * k, width)
        theme.write(p, name, self.text(), size, "on_desk", 700)
        if warm > .02 and theme.is_dark():                         # black letters where the ink already is
            p.save()
            p.setClipRect(mark)
            theme.write(p, name, self.text(), size, theme.BLACK, 700)
            p.restore()
        theme.write(p, span(self, 246 * k, self.width() - 246 * k), tr("home." + self.name), 16 * k, "on_desk", 400)


class HomePage(Painted, QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_ = window
        self.sheet = CoverSheet({name: tr("home.word." + name) for name in ENTRIES}, texts.language())
        self.lit, self.lights = "", dict.fromkeys(ENTRIES, 1.0)          # the chosen word; how strong each stroke is
        self.entries = [Entry(name, self) for name in ENTRIES]
        self.title = None
        self.born, self.view = time.perf_counter(), None                 # the flight begins; the last picture
        self.lean, self.mouse = [0.0, 0.0], (0.0, 0.0)                   # the sheet leans towards the mouse
        self.setMouseTracking(True)
        other = "en" if texts.language() == "ar" else "ar"
        self.tools = [Button("", "gear", "desk", tr("nav.settings"), lambda: window.go("settings"), 38),
                      Button("EN" if other == "en" else "ع", "", "desk", tr("set.language"),
                             lambda: window.pages["settings"].set_language(other), 38, size=16)]
        for tool in self.tools:
            tool.setParent(self)
        self.timer = QTimer(self, interval=16)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.fly)

    # ---------- places ----------
    def resizeEvent(self, _):
        self.k = k = min(self.width() / 1366, self.height() / 697)
        rtl, margin = right_to_left(self), 40 * k
        width, high = 600 * k, 58 * k
        top = self.height() - 4 * high - 22 * k
        for i, entry in enumerate(self.entries):
            x = self.width() - margin - width + 20 * k if rtl else margin - 20 * k
            entry.setGeometry(round(x), round(top + i * high), round(width), round(high))
        for i, tool in enumerate(self.tools):
            tool.resize(tool.sizeHint().expandedTo(tool.minimumSize()))
            x = margin + i * 42
            tool.move(round(self.width() - x - tool.width() if rtl else x), round(18 * k))
        self.title = self._title(top)
        self.tick()

    def _title(self, bottom):
        """The name of the application, painted once: it is large. The letters themselves are measured, so
        the lines stand close and never touch, in every language."""
        ratio, k, rtl = self.devicePixelRatioF(), self.k, right_to_left(self)
        out = QPixmap(round(700 * k * ratio), round(bottom * ratio))
        out.setDevicePixelRatio(ratio)
        out.fill(Qt.transparent)
        p = theme.QPainter(out)
        p.setRenderHints(theme.QPainter.Antialiasing | theme.QPainter.TextAntialiasing)
        p.setLayoutDirection(self.layoutDirection())
        tone, about = "hue" if theme.is_dark() else "on_desk", bottom - (ABOUT + 26) * k
        shapes = [theme.outline(word) for word in tr("app.name").split()]
        slit = .1 * max(ink.height() for _, ink in shapes)
        zoom = min(TITLE[0] * k / max(ink.width() for _, ink in shapes),
                   TITLE[1] * k / (sum(ink.height() for _, ink in shapes) + slit * (len(shapes) - 1)))
        y = about - 20 * k                                             # from the last line up
        for path, ink in reversed(shapes):
            p.save()
            p.translate(700 * k - zoom * ink.right() if rtl else -zoom * ink.left(), y - zoom * ink.bottom())
            p.scale(zoom, zoom)
            p.fillPath(path, theme.color(tone))
            p.restore()
            y -= zoom * (ink.height() + slit)
        area = QRectF((700 - 560) * k if rtl else 0, about, 560 * k, ABOUT * k)
        theme.paragraph(p, area, tr("app.about"), 17 * k, "on_desk", 400)
        p.end()
        return out

    # ---------- the flight ----------
    def fly(self):
        self.tick()
        self.repaint(self._sheet_area())                                 # at once: every picture is seen, none waits

    def tick(self):
        """The next picture of the sheet."""
        if self.title is None:
            return
        now, k, rtl = time.perf_counter() - self.born, self.k, right_to_left(self)
        land = 1 - (1 - min(1.0, now / FLY)) ** 3
        for i in range(2):
            self.lean[i] += (self.mouse[i] - self.lean[i]) * .09
        sway = math.sin(.7 * now), math.sin(.9 * now + 1)
        x, y, z = POSE
        side = 1 if rtl else -1
        angles = (x + 1.6 * sway[0] - 7 * self.lean[1] + 30 * (1 - land),
                  side * (y + 34 * (1 - land)) + 1.6 * sway[1] + 9 * self.lean[0],
                  side * (z - 26 * (1 - land)) + .5 * sway[0])
        width = round(min(900 * k, self.width()))                         # the part of the page with the sheet
        middle = (386 * k - 620 * k * (1 - land), 392 * k + 5 * sway[1])
        if not rtl:
            middle = width - middle[0], middle[1]
        goals = {name: 1.0 if self.lit in ("", name) else PALE for name in ENTRIES}
        fading = any(abs(goals[n] - self.lights[n]) > .01 for n in ENTRIES)
        self.lights = {n: v + .22 * (goals[n] - v) if fading else goals[n] for n, v in self.lights.items()}
        busy = fading or now < .75 + DRAW * len(ENTRIES) or max(abs(m - a) for m, a in zip(self.mouse, self.lean)) > .02
        self.timer.setInterval(16 if busy else 33)                        # it only sways: half the work is enough
        self.sheet.mark({name: (now - .75 - DRAW * i) / DRAW if now < .75 + DRAW * (i + 1) else 1.0
                         for i, name in enumerate(ENTRIES)}, self.lights)
        desk = theme.color("desk")
        ratio = self.devicePixelRatioF()
        size = round(width * ratio), round(self.height() * ratio)
        self.pixels = self.sheet.show(size, [m * ratio for m in middle], 880 * k * ratio, angles,      # the memory
                                      (desk.blue(), desk.green(), desk.red()))                         # of the image
        self.view = QImage(self.pixels.data, *size, 4 * size[0], QImage.Format_RGB32)
        self.view.setDevicePixelRatio(ratio)
        self.update(self._sheet_area())

    def _sheet_area(self):
        width = round(min(900 * self.k, self.width()))
        return QRectF(0 if right_to_left(self) else self.width() - width, 0, width, self.height()).toRect()

    def paint(self, p):
        area = self._sheet_area()
        if self.view is None:
            return
        p.fillRect(QRectF(self.rect()).adjusted(0 if area.x() else area.width(), 0, 0 if not area.x() else -area.width(), 0),
                   theme.color("desk"))
        p.drawImage(area.topLeft(), self.view)
        ratio, k = self.title.devicePixelRatio(), self.k
        x = self.width() - 40 * k - self.title.width() / ratio if right_to_left(self) else 40 * k
        p.drawPixmap(QPointF(round(x), 0), self.title)

    # ---------- the mouse ----------
    def light(self, name):
        """This word is strong, on the sheet and in the list; the others are pale. "": all are strong."""
        if name != self.lit:
            self.lit = name
            self.setCursor(Qt.PointingHandCursor if name else Qt.ArrowCursor)
            for entry in self.entries:
                entry.update()

    def _name_at(self, pos):
        area = self._sheet_area()
        if self.view is None or not area.contains(pos.toPoint()):
            return ""
        ratio = self.devicePixelRatioF()
        return self.sheet.name_at((pos.x() - area.x()) * ratio, pos.y() * ratio)

    def mouseMoveEvent(self, event):
        pos = event.position()
        self.mouse = 2 * pos.x() / self.width() - 1, 2 * pos.y() / self.height() - 1
        self.light(self._name_at(pos))

    def mouseReleaseEvent(self, event):
        name = self._name_at(event.position())
        if name:
            self.window_.go(name)

    # ---------- coming and going ----------
    def enter(self):
        self.born = time.perf_counter()
        self.light("")
        self.timer.start()

    def leave(self):
        self.timer.stop()

    def close_page(self):
        self.timer.stop()
