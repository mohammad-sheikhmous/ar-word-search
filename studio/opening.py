"""A page on which nothing is open yet: its name in large letters, the ways to begin, and examples."""
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtWidgets import QAbstractButton, QSizePolicy, QWidget

from . import examples, theme
from .texts import tr
from .theme import EDGE, SLIT
from .widgets import Keyed, Painted, Picture, Warm, column, label, mix, plain, right_to_left, row, span, whole

SIDES, GAP = EDGE + 18, 48                    # px: left and right of everything, between the name and the choices
WAYS, TEXT, SHELF = 506, 560, 168             # px: width of the choices and of the sentence, height of the examples


class Choice(Painted, Warm, Keyed, QAbstractButton):
    """One way to begin. The first one, the most usual, is large and dark."""

    def __init__(self, text, note, icon, on, large=False):
        super().__init__()
        self.setText(text)
        self.note, self.icon_name, self.large = note, icon, large
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.clicked.connect(lambda: on())

    def enlarge(self, k):
        self.larger = k
        self.setFixedHeight(round(k * (128 if self.large else 108)))

    def sizeHint(self):
        return QSize(150, self.height())

    def paint(self, p):
        area, warm = whole(self), max(self.warm, float(self.marked), float(self.isDown()))
        ground = theme.BLACK if self.large else "panel"
        theme.block(p, area, mix(ground, "hue", warm))
        ink, quiet = ((theme.WHITE, theme.FAINT) if self.large else ("ink", "ink2"))
        ink, quiet = mix(ink, theme.BLACK, warm), mix(quiet, theme.BLACK, warm)
        if self.large:
            theme.icon(p, self.icon_name, span(self, 26, 60).center(), 60, mix("hue", theme.BLACK, warm))
            theme.write(p, span(self, 114, 340, area.height() / 2 - 37, 40), self.text(), 27, ink, 600)
            theme.write(p, span(self, 114, 340, area.height() / 2 + 5, 28), self.note, 16, quiet, 400)
            arrow = span(self, area.width() - 52 + 6 * warm, 22).center()
            theme.icon(p, "back" if right_to_left(self) else "next", arrow, 22, mix("hue", theme.BLACK, warm))
        else:
            theme.icon(p, self.icon_name, span(self, 16, 26, 16, 26).center(), 26, mix("accent", theme.BLACK, warm))
            theme.write(p, span(self, 16, area.width() - 24, area.height() - 58, 26), self.text(), 17, ink, 600)
            theme.write(p, span(self, 16, area.width() - 24, area.height() - 33, 22), self.note, 13, quiet, 400)


class Opening(Painted, QWidget):
    """choices: [(name of its texts, icon, function)]; the first one is the most usual."""

    def __init__(self, page, choices, window, on_example, count=7):
        super().__init__()
        self.page, self.k = page, 0.0
        self.text, self.head = label(tr("open." + page), wrap=True), label(tr("open.examples"))
        self.choices = [Choice(tr(name), tr(name + ".note"), icon, on, i == 0) for i, (name, icon, on) in enumerate(choices)]
        self.ways = plain(column(self.choices[0], row(*self.choices[1:])))
        shelf, shown = window.session.shelf, examples.available()[:count]
        self.pictures = {e.name: Picture(tr("example." + e.name), tr("example." + e.note), SHELF, lambda e=e: on_example(e))
                         for e in shown}
        for name, picture in self.pictures.items():
            picture.set_picture(shelf.pictures.get(name))
        shelf.done.connect(self.arrived)
        self.setLayout(column(None, row(plain(column(None, self.text, gap=0)), None, self.ways, gap=20), None, self.head, 2,
                              row(*self.pictures.values(), gap=SLIT), margins=(SIDES, 10, SIDES, SIDES), gap=6))
        self.enlarge(1.0)

    def enlarge(self, k):
        """On a large screen everything grows."""
        self.k = k
        self.ways.setFixedWidth(round(k * WAYS))
        for choice in self.choices:
            choice.enlarge(k)
        for picture in self.pictures.values():
            picture.larger = k
            picture.setFixedHeight(round(k * SHELF))
        tone = theme.color("on_desk").name()
        for widget, size, weight in ((self.text, 18, 400), (self.head, 16, 600)):
            widget.setStyleSheet(f"color: {tone}; font-size: {round(k * size)}px; font-weight: {weight};")

    def resizeEvent(self, _):
        k = round(min(2.0, max(1.0, min(self.width() / 1366, self.height() / 641))), 2)
        if k != self.k:
            self.enlarge(k)
        self.text.setFixedWidth(round(min(k * TEXT, self._room())))

    def _room(self):
        """The width beside the choices."""
        return self.width() - 2 * SIDES - self.k * WAYS - GAP

    def arrived(self, name, image):
        if name in self.pictures:
            self.pictures[name].set_picture(image)

    def paint(self, p):
        """The name of the page fills the room beside the choices."""
        top, bottom = (w.mapTo(self, QPoint(0, 0)).y() for w in (self.ways, self.text))
        theme.title(p, span(self, SIDES, self._room(), top, bottom - top - 16), tr("nav." + self.page),
                    "hue" if theme.is_dark() else "on_desk", right_to_left(self))
