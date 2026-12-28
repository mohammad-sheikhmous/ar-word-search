"""The controls that several pages share. Everything is painted with theme.py and turns around for
Arabic, where a page is read from right to left. Qt helps: Qt.AlignLeft means the side where a line
starts, which is the right side in Arabic."""
import html
import re
from dataclasses import dataclass

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QPointF, QRectF, QSize, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QCursor, QFontMetricsF, QPainter, QPen, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (QAbstractButton, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea,
                               QSizePolicy, QTextEdit, QVBoxLayout, QWidget)

from ar_wordsearch import arabic

from . import texts, theme
from .texts import tr
from .theme import FIGURES, SLIT


def right_to_left(widget):
    return widget.layoutDirection() == Qt.RightToLeft


class Painted:
    """For widgets that are painted by hand: they have paint(painter). The painter is always closed,
    also after an error: Qt ends the whole application when one stays open."""
    larger = 1.0                                 # everything is painted this much larger, see Opening

    def paintEvent(self, _):
        painter = QPainter(self)
        try:
            painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            painter.scale(self.larger, self.larger)
            self.paint(painter)
        finally:
            painter.end()


def side(text_starts_right):
    """Alignment to the right or left side of the screen, whatever language the text itself has."""
    return Qt.AlignAbsolute | Qt.AlignVCenter | (Qt.AlignRight if text_starts_right else Qt.AlignLeft)


def whole(widget):
    """The area of a widget, in the units in which it is painted."""
    return QRectF(0, 0, widget.width() / widget.larger, widget.height() / widget.larger)


def span(widget, x, width, y=0.0, height=None):
    """A rectangle that begins x px after the side where a line starts."""
    area = whole(widget)
    x = area.width() - x - width if right_to_left(widget) else x
    return QRectF(x, y, width, area.height() if height is None else height)


class Paragraph(QLabel):
    """A text of several lines. spacing: distance of the lines in percent of what the typeface asks for."""

    def __init__(self, text, spacing=128):
        super().__init__()
        self.spacing = spacing
        self.setWordWrap(True)
        self.setText(text)

    def setText(self, text):
        text = html.escape(text).replace("\n", "<br>")
        super().setText(f'<p style="margin: 0; line-height: {self.spacing}%">{text}</p>' if text else "")


def label(text="", role="", wrap=False):
    out = Paragraph(text, 108 if role == "title" else 128) if wrap else QLabel(text)
    if role:
        out.setProperty("role", role)
    out.setAlignment(side(texts.language() == "ar"))
    out.setContentsMargins(0, 2, 0, 3)           # the tails of Arabic letters are longer than the font says
    return out


class WordEditor(QTextEdit):
    """One word per line. The words start on the side of their language. page: whose colours it has."""

    def __init__(self, page=None):
        super().__init__()
        self.setAcceptRichText(False)
        self.setStyleSheet(theme.field_style(page))
        self.textChanged.connect(self._arrange)

    def _arrange(self):
        form = QTextBlockFormat()
        form.setLineHeight(140, QTextBlockFormat.ProportionalHeight.value)
        form.setAlignment(side(arabic.is_arabic(self.toPlainText())))
        cursor = QTextCursor(self.document())
        self.blockSignals(True)                  # else this change would call _arrange again
        cursor.joinPreviousEditBlock()           # one step for "undo", together with the typing
        cursor.select(QTextCursor.Document)
        cursor.mergeBlockFormat(form)
        cursor.endEditBlock()
        self.blockSignals(False)


def row(*items, gap=SLIT, margins=(0, 0, 0, 0)):
    """A line of widgets. None is a stretch, a number an empty space."""
    return _fill(QHBoxLayout(), items, gap, margins)


def column(*items, gap=SLIT, margins=(0, 0, 0, 0)):
    return _fill(QVBoxLayout(), items, gap, margins)


def _fill(layout, items, gap, margins):
    layout.setSpacing(gap)
    layout.setContentsMargins(*margins)
    for item in items:
        if item is None:
            layout.addStretch(1)
        elif isinstance(item, int):
            layout.addSpacing(item)
        elif isinstance(item, QWidget):
            layout.addWidget(item)
        else:
            layout.addLayout(item)
    return layout


def clear(layout):
    """Take all widgets out of a layout. Hidden at once: Qt deletes them a moment later."""
    while layout.count():
        widget = layout.takeAt(0).widget()
        widget.hide()
        widget.deleteLater()


def card(layout, width=None):
    """A white block around a layout."""
    out = QFrame()
    out.setProperty("card", True)
    out.setLayout(layout)
    if width:
        out.setFixedWidth(width)
    return out


class Rule(Painted, QWidget):
    """A thin line between two groups of keys in a bar."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(13, 24)

    def paint(self, p):
        p.fillRect(QRectF(6, 0, 1, 24), theme.color("over"))


def bar(*items):
    """A strip of paper with keys on it."""
    out = card(row(*items, gap=2, margins=(5, 4, 5, 4)))
    out.setFixedHeight(52)
    return out


def plain(layout, width=None):
    """A widget that only holds a layout."""
    out = QWidget()
    out.setLayout(layout)
    if width:
        out.setFixedWidth(width)
    return out


def scrolling(widget):
    out = QScrollArea()
    out.setWidget(widget)
    out.setWidgetResizable(True)
    out.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return out


def drop_menu(owner, page):
    """A menu in the colours of a page."""
    menu = QMenu(owner)
    menu.setWindowFlags(menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
    menu.setAttribute(Qt.WA_TranslucentBackground)               # for its round corners
    menu.setStyleSheet(theme.menu_style(page))
    return menu


def slide(owner, function, start, end, ms=220, curve=QEasingCurve.OutCubic):
    """Call function(value) with values that run from start to end. A method can only run once at a time:
    a new call ends the last one. ms = 0: at once at the end."""
    running = owner.__dict__.setdefault("slides", {})
    name = function.__name__ if hasattr(function, "__self__") else None
    if name in running:
        try:
            running.pop(name).stop()
        except RuntimeError:                     # it was stopped before, and Qt has deleted it
            pass
    if ms == 0:
        return function(end)
    animation = QVariantAnimation(owner)
    animation.setStartValue(start)
    animation.setEndValue(end)
    animation.setDuration(ms)
    animation.setEasingCurve(curve)
    animation.valueChanged.connect(function)
    if name:
        running[name] = animation
        animation.finished.connect(lambda: running.pop(name, None))
    animation.start(QAbstractAnimation.DeleteWhenStopped)
    return animation


def mix(a, b, t):
    """A colour between two others."""
    a, b = theme.color(a), theme.color(b)
    return QColor.fromRgbF(*(min(1.0, max(0.0, x + (y - x) * t)) for x, y in zip(a.getRgbF(), b.getRgbF())))


class Warm:
    """For buttons: `warm` runs from 0 to 1 while the mouse is over them."""
    warm, watch = 0.0, None

    def _warm(self, value):
        self.warm = value
        self.update()

    def enterEvent(self, event):
        super().enterEvent(event)
        if self.isEnabled():
            slide(self, self._warm, self.warm, 1.0, 110)
            if self.watch is None:                   # Qt does not always tell that the mouse has gone: not
                self.watch = QTimer(self, interval=150)       # while a menu was open, or after a new page came
                self.watch.timeout.connect(self._look)
            self.watch.start()

    def _look(self):
        if not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
            self.cool()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.cool()

    def cool(self):
        """The mouse has gone."""
        if self.watch is not None:
            self.watch.stop()
        slide(self, self._warm, self.warm, 0.0, 170)

    def hideEvent(self, event):
        super().hideEvent(event)
        if self.watch is not None:
            self.watch.stop()
        self.warm = 0.0


class Keyed:
    """`marked` is true while the focus is here and came from the keyboard. Only then a frame is needed:
    whoever has clicked knows where."""
    by_key = False

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if event.reason() not in (Qt.ActiveWindowFocusReason, Qt.PopupFocusReason):      # then it was here before
            self.by_key = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)

    @property
    def marked(self):
        return self.by_key and self.hasFocus()


# fill, text, icon; then the same three under the mouse
LOOKS = {
    "main": ("panel", "ink", "ink", "hue", theme.BLACK, theme.BLACK),               # a key of its own on the desk
    "bar": ("panel", "ink", "ink", "over", "ink", "ink"),                           # a key in a bar: only its icon
    "plain": ("cell", "ink", "ink", "over", "ink", "ink"),                          # a cell on the paper
    "desk": ("desk_cell", "on_desk", "on_desk", "mark", "on_mark", "on_mark"),      # a quiet cell on the desk
    "band": ("#33363E", theme.WHITE, theme.WHITE, "hue", theme.BLACK, theme.BLACK), # a cell on a dark block
}


class Button(Painted, Warm, Keyed, QPushButton):
    """kind: one of LOOKS, or the name of a page: then the button leads there and has its colour.
    wide: the text at the start and an arrow at the end, instead of both in the middle. A wide button
    to a page is paper with a mark of the highlighter, which runs over all of it under the mouse.
    tail: another icon at the end, or None."""
    GAP = 10
    held = False                                 # stays dark: the page it leads to is open

    def __init__(self, text="", icon="", kind="plain", tip="", on=None, height=38, toggles=False, wide=False, size=15,
                 tail=""):
        super().__init__()
        self.name, self.kind, self.wide, self.size_ = icon, kind, wide, size
        self.tail = "next" if wide and tail == "" else tail or ""
        self.ICON = 26 if height > 50 else 20
        self.setText(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)         # a click does not take the space key away from the page
        self.setFixedHeight(height)
        self.setCheckable(toggles)
        self.setSizePolicy(QSizePolicy.Expanding if wide else QSizePolicy.Minimum, QSizePolicy.Fixed)
        if not text:
            self.setFixedWidth(height)
        if tip:
            self.setToolTip(tip)
            self.setAccessibleName(tip)
        if on:
            (self.toggled if toggles else self.clicked).connect((lambda state: on(state)) if toggles else lambda: on())

    def set_icon(self, name):
        if name != self.name:
            self.name = name
            self.update()

    def setText(self, text):
        super().setText(text)
        self.updateGeometry()

    def setMenu(self, menu):
        super().setMenu(menu)
        menu.aboutToHide.connect(self.update)    # it looked chosen while its menu was open

    def sizeHint(self):
        width = theme.advance(self.text(), self.size_, 500) if self.text() else 0
        icons = (self.ICON if self.name else 0) + (self.ICON if self.tail else 0)
        return QSize(round(width + icons + self.GAP * (bool(self.name and self.text()) + bool(self.tail))) + 32, self.height())

    def minimumSizeHint(self):
        return QSize(60, self.height()) if self.wide else self.sizeHint()

    def looks(self):
        """(fill, text, icon) as colours, between the two states."""
        if self.kind in LOOKS:
            look = LOOKS[self.kind]
            if not self.isEnabled() and self.kind != "plain":        # a block that has sunk into the desk
                tone = mix("desk", "on_desk", .42)
                return theme.color("desk_cell"), tone, tone
            if self.isChecked():
                return theme.color("hue"), theme.color(theme.BLACK), theme.color(theme.BLACK)
            chosen = self.held or self.menu() is not None and self.menu().isVisible()
            fill, text, icon = (mix(a, b, 1.0 if chosen else self.warm) for a, b in zip(look[:3], look[3:]))
        elif self.wide:
            fill, text, icon = theme.color("panel"), mix("ink", theme.BLACK, self.warm), theme.color(theme.BLACK)
        else:
            fill = mix(theme.page_hue(self.kind), theme.WHITE, .22 * self.warm)
            text = icon = theme.color(theme.BLACK)
        return (mix(fill, theme.BLACK, .14) if self.isDown() else fill), text, icon

    def paint(self, p):
        fill, tone, icon_tone = self.looks()
        if not self.isEnabled() and self.kind in ("bar", "plain", *theme.HUES):
            p.setOpacity(.36)
        area, leads = QRectF(self.rect()), self.wide and self.kind not in LOOKS
        corner, tab = min(theme.RADIUS, .26 * self.height()), self.height() + 2.0
        theme.block(p, area, fill, corner)
        if leads:                                          # the mark of the highlighter at the start
            p.save()
            p.setClipPath(theme.rounded(area, corner))
            p.fillRect(span(self, 0, tab + (self.width() - tab) * self.warm), theme.page_hue(self.kind))
            p.restore()
        if self.marked:
            theme.frame(p, area, "ink" if self.kind in LOOKS else theme.BLACK, 2.5, corner)
        rtl, middle, text = right_to_left(self), area.center().y() + self.isDown(), self.text()
        if not text:
            theme.icon(p, self.name, QPointF(area.center().x(), middle), min(24, round(.52 * self.height())), icon_tone)
            return
        tail, start = self.tail, (tab - self.ICON) / 2 if leads else 14.0
        ends = tab + 14 if leads else start + (self.ICON + self.GAP) * bool(self.name)
        room = self.width() - ends - 14 - (self.ICON + self.GAP if tail else 0)
        text = QFontMetricsF(theme.font(self.size_, 500)).elidedText(text, Qt.ElideRight, room + 2)
        width = theme.advance(text, self.size_, 500)
        # everything in the middle, or the text at the start and the arrow at the end
        x = start if self.wide else (self.width() - width - (self.ICON + self.GAP) * (bool(self.name) + bool(self.tail))) / 2

        def at(start, length):
            return self.width() - start - length if rtl else start
        if self.name:
            theme.icon(p, self.name, QPointF(at(x, self.ICON) + self.ICON / 2, middle), self.ICON, icon_tone)
            x = ends if self.wide else x + self.ICON + self.GAP
        theme.write(p, QRectF(at(x, width), self.isDown(), width, self.height()), text, self.size_, tone, 500)
        if tail:
            end = self.width() - 14 - self.ICON + 4 * self.warm * (tail == "next") if self.wide else x + width + self.GAP
            if tail == "next" and rtl:
                tail = "back"
            small = 13 if tail == "down" else 17
            theme.icon(p, tail, QPointF(at(end, self.ICON) + self.ICON / 2, middle), small, tone)


class Switch(Painted, Warm, Keyed, QAbstractButton):
    """On or off: a cell that is filled or empty, and its name. alone: it stands on the desk and brings
    its own paper."""

    def __init__(self, text, on=None, checked=False, tip="", height=34, alone=False):
        super().__init__()
        self.alone = alone
        self.setText(text)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setToolTip(tip)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.filled = float(checked)
        self.toggled.connect(lambda state: slide(self, self._move, self.filled, float(state), 130))
        if on:
            self.toggled.connect(on)

    def _move(self, value):
        self.filled = value
        self.update()

    def show_state(self, on):
        """Change it without telling anybody."""
        self.blockSignals(True)
        self.setChecked(on)
        self.blockSignals(False)
        self._move(float(on))

    def sizeHint(self):
        return QSize(round(theme.advance(self.text(), 14, 500)) + 54, self.height())

    def paint(self, p):
        if not self.isEnabled():
            p.setOpacity(.4)
        area = QRectF(self.rect())
        if self.alone or self.warm > 0:
            theme.block(p, area, mix("panel", "cell", self.warm), 9)
        if self.marked:
            theme.frame(p, area, "ink", 2.5, 9)
        box = span(self, 10, 18, self.height() / 2 - 9, 18)
        theme.block(p, box, "cell", 5)
        theme.frame(p, box, mix("over", "ink", .3), 1.5, 4.5)
        if self.filled > 0:
            rest = 9 * (1 - self.filled)
            theme.block(p, box.adjusted(rest, rest, -rest, -rest), "mark", 5)
            if self.filled > .6:
                theme.icon(p, "check", box.center(), 13, "on_mark")
        theme.write(p, span(self, 37, self.width() - 40), self.text(), 14, mix("ink2", "ink", self.filled), 500)


# ground, text; then the chosen one
CHOICES = {"desk": ("desk_cell", "on_desk", "mark", "on_mark"), "panel": ("cell", "ink", "mark", "on_mark"),
           "paper": ("panel", "ink", "mark", "on_mark")}


class Segments(Painted, Keyed, QWidget):
    """Some choices next to each other on one ground; a solid block moves to the chosen one."""
    chosen = Signal(str)
    GAP, ROUND = 0, 9

    def __init__(self, options, value="", height=36, on=None, look="desk", fill=False, size=14, face=theme.TEXT):
        """options: (key, text, icon). fill: the cells share the whole width."""
        super().__init__()
        self.options, self.value, self.over = list(options), value, None
        self.look, self.fill, self.size_, self.face = CHOICES[look], fill, size, face
        self.setFixedHeight(height)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.widths = [theme.advance(text, size, 500, face) * bool(text) + (18 + 8 * bool(text) if icon else 0) + 24
                       for _, text, icon in self.options]
        if fill:
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        else:
            self.setFixedWidth(round(sum(self.widths) + self.GAP * (len(self.options) - 1)))
        self.mark = None
        if on:
            self.chosen.connect(on)

    def _areas(self):
        x, out, count = 0.0, [], len(self.options)
        for width in self.widths:
            if self.fill:
                width = (self.width() - self.GAP * (count - 1)) / count
            out.append(span(self, x, width))
            x += width + self.GAP
        return out

    def _area(self, key):
        keys = [o[0] for o in self.options]
        return self._areas()[keys.index(key)] if key in keys else None

    def set_value(self, key):
        """Change the choice without the signal."""
        if key == self.value:
            return
        start, self.value = self.mark or self._area(self.value), key
        end = self._area(key)
        if start and end:
            slide(self, self._move, start, end, 170)
        else:
            self._move(end)

    def _move(self, area):
        self.mark = area
        self.update()

    def resizeEvent(self, _):
        self.mark = self._area(self.value)

    def changeEvent(self, event):
        if event.type() == event.Type.LayoutDirectionChange:
            self.mark = self._area(self.value)
            self.update()

    def _choose(self, key):
        self.set_value(key)
        self.chosen.emit(key)

    def _at(self, pos):
        return next((o[0] for o, a in zip(self.options, self._areas()) if a.contains(QPointF(pos))), None)

    def mouseReleaseEvent(self, event):
        key = self._at(event.position())
        if key and self.isEnabled():
            self._choose(key)

    def mouseMoveEvent(self, event):
        self.over = self._at(event.position())
        self.update()

    def leaveEvent(self, _):
        self.over = None
        self.update()

    def keyPressEvent(self, event):
        step = {Qt.Key_Right: 1, Qt.Key_Left: -1}.get(event.key())
        if step is None:
            return super().keyPressEvent(event)
        keys = [o[0] for o in self.options]
        i = keys.index(self.value) + (-step if right_to_left(self) else step) if self.value in keys else 0
        self._choose(keys[max(0, min(len(keys) - 1, i))])

    def paint(self, p):
        ground, tone, chosen, chosen_tone = self.look
        if not self.isEnabled():
            p.setOpacity(.4)
        theme.block(p, QRectF(self.rect()), ground, self.ROUND + 1)
        over = self._area(self.over) if self.over != self.value else None
        if over:
            theme.block(p, over.adjusted(3, 3, -3, -3), theme.color(tone, .09), self.ROUND - 2)
        mark = self.mark or self._area(self.value)
        if mark:
            theme.block(p, mark.adjusted(3, 3, -3, -3), chosen, self.ROUND - 2)
            if self.marked:
                theme.frame(p, mark.adjusted(3, 3, -3, -3), "hue" if not theme.is_dark() else theme.WHITE, 2.5, self.ROUND - 2)
        for option, area in zip(self.options, self._areas()):
            self.draw(p, option, area, chosen_tone if option[0] == self.value else tone)

    def draw(self, p, option, area, tone):
        """What stands in a cell."""
        _, text, icon = option
        if icon:
            rtl = right_to_left(self)
            x = area.center().x() if not text else area.right() - 21 if rtl else area.left() + 21
            theme.icon(p, icon, QPointF(x, area.center().y()), 18, tone)
            if text:
                area = area.adjusted(0, 0, -26, 0) if rtl else area.adjusted(26, 0, 0, 0)
        theme.write(p, area, text, self.size_, tone, 500, self.face, Qt.AlignHCenter)


class SourceButton(Button):
    """The name of what is open now; a click shows what else can be opened."""

    def __init__(self, menu, kind="bar", height=44):
        super().__init__("…", "image", kind, height=height, wide=True)
        self.setMenu(menu)
        self.setMinimumWidth(176)

    def set_source(self, icon, name):
        self.name = icon
        self.setText(name)
        self.setToolTip(name)

    def paint(self, p):
        fill, tone, icon_tone = self.looks()
        theme.block(p, QRectF(self.rect()), fill, 9)
        if self.marked:
            theme.frame(p, QRectF(self.rect()), "ink", 2.5, 9)
        middle, more = self.height() / 2, tr("open.change") if self.width() > 300 else ""
        end = theme.advance(more, 14, 500) + 48 if more else 34
        theme.icon(p, self.name, QPointF(span(self, 14, 22).center().x(), middle), 22, icon_tone)
        room = self.width() - 50 - end - 10
        short = Qt.ElideMiddle if "." in self.text()[-5:] else Qt.ElideRight         # the ending of a file stays
        text = QFontMetricsF(theme.font(15, 500)).elidedText(self.text(), short, room + 2)
        theme.write(p, span(self, 48, room), text, 15, tone, 500)
        quiet = mix(tone, fill, .3) if self.kind != "desk" else tone
        theme.write(p, span(self, self.width() - end, end), more, 14, quiet, 400)
        theme.icon(p, "down", QPointF(span(self, self.width() - 34, 20).center().x(), middle), 13, quiet)


# ---------- the word list ----------
@dataclass
class Word:
    """A word of the list. state: "open", "found", "doubt", "missing", "machine" (claimed by the
    machine), "absent" (the player saw that it is not on the sheet) or "given" (shown at the end)."""
    text: str
    color: object = None         # QColor of its ink
    state: str = "open"
    note: str = ""               # "2/3", "×2"
    part: float = None           # how much of its line is drawn on the sheet; None: the list draws it by itself


class WordList(Painted, QWidget):
    """The words in two columns as on a printed sheet, as large as there is room. A word that is found
    gets its stroke here too, in the same ink as on the sheet."""
    clicked = Signal(str)
    SIZES = (27, 25, 23, 21, 19, 17, 15)

    def __init__(self, on=None, tip=""):
        super().__init__()
        self.words, self.areas, self.chosen, self.over = [], [], None, None
        self.shaken, self.grown, self.size_ = {}, {}, self.SIZES[-1]
        self.tip = tip
        self.setMouseTracking(True)
        if on:
            self.clicked.connect(on)

    def set_words(self, words, chosen=None):
        if words == self.words and chosen == self.chosen:
            return
        before = {w.text for w in self.words if w.state in ("found", "doubt")}
        self.words, self.chosen = list(words), chosen
        for word in self.words:
            if word.part is None and word.state in ("found", "doubt") and word.text not in before:
                self.grown[word.text] = 0.0
                slide(self, lambda value, text=word.text: self._grow(text, value), 0.0, 1.0, 320)
        self._arrange()
        self.update()

    def _grow(self, text, value):
        self.grown[text] = value
        self.update()

    def shake(self, text):
        """A wrong answer: the word moves left and right."""
        def move(value):
            self.shaken[text] = 5 * value * (-1) ** int(value * 9)
            self.update()
        slide(self, move, 1.0, 0.0, 380)

    def _width(self, word, size):
        return (theme.advance(word.text, size, 600) + 1.3 * size + 1.3 * size * (word.state in ("machine", "absent")) +
                (theme.advance(word.note, .8 * size, face=FIGURES) + .4 * size if word.note else 0))

    def _arrange(self):
        """The largest letters with which all words can be seen at once, and lines that use the rest."""
        room = self.parentWidget().height() if self.parentWidget() else self.height()
        for size in self.SIZES:
            widths = [self._width(word, size) for word in self.words]
            first, second = (max(widths[i::2], default=0) for i in (0, 1))
            columns = 2 if first + 6 + second <= self.width() else 1
            lines, line = max(1, -(-len(self.words) // columns)), 2.1 * size
            if lines * line <= room and max(widths, default=0) <= self.width():
                break
        self.size_, line = size, min(max(line, room / lines), 2.6 * size)
        middle = min(max(first + 6, self.width() / 2), self.width() - second)              # here the second column begins
        self.areas = [span(self, i % columns * middle, width, i // columns * line, 1.62 * size)
                      for i, width in enumerate(widths)]
        self.setMinimumHeight(round(lines * line - .4 * size))

    def resizeEvent(self, _):
        self._arrange()

    def showEvent(self, event):
        super().showEvent(event)
        self.parentWidget().installEventFilter(self)          # the room can change while this list stays as it is

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Resize:
            self._arrange()
            self.update()
        return False

    def _at(self, pos):
        return next((w.text for w, a in zip(self.words, self.areas) if a.contains(QPointF(pos))), None)

    def mouseMoveEvent(self, event):
        self.over = self._at(event.position())
        self.setCursor(Qt.PointingHandCursor if self.over else Qt.ArrowCursor)
        self.setToolTip(self.tip if self.over else "")
        self.update()

    def leaveEvent(self, _):
        self.over = None
        self.update()

    def mouseReleaseEvent(self, event):
        text = self._at(event.position())
        if text:
            self.clicked.emit(text)

    def paint(self, p):
        for word, area in zip(self.words, self.areas):
            area = area.translated(self.shaken.get(word.text, 0), 0)
            inked, over = word.state in ("found", "doubt", "machine", "given"), word.text == self.over
            quiet = self.chosen is not None and self.chosen != word.text
            faint = "ink2" if over else "ink3"
            self._write(p, word, area, faint if word.state in ("missing", "absent") or quiet else "ink", over)
            part = 0.0 if not inked or quiet else self.grown.get(word.text, 1.0) if word.part is None else word.part
            if part > 0:                                  # the ink, and black letters where it already is
                length = area.height() + (area.width() - area.height()) * part
                ink = QRectF(area.right() - length if right_to_left(self) else area.left(), area.y(), length, area.height())
                theme.stroke(p, ink, mix(word.color or "ink3", theme.WHITE, .35 * over))
                p.save()
                p.setClipRect(ink)
                self._write(p, word, area, theme.BLACK)
                p.restore()
            elif quiet and inked:                         # another word is shown alone
                p.fillRect(area.adjusted(.65 * self.size_, area.height() - 2, -.65 * self.size_, 1), word.color)

    def _write(self, p, word, area, tone, over=False):
        """The word, with what stands behind it."""
        rtl, size = right_to_left(self), self.size_
        if over:
            theme.stroke(p, area, "cell")
        inner = area.adjusted(.65 * size, 0, -.65 * size, 0)
        theme.write(p, inner, word.text, size, tone, 600, struck=word.state == "absent")
        x = theme.advance(word.text, size, 600) + .35 * size
        if word.state in ("machine", "absent"):
            x += .5 * size
            theme.icon(p, "robot" if word.state == "machine" else "check",
                       QPointF(inner.right() - x if rtl else inner.left() + x, area.center().y()), .95 * size, tone)
        if word.note:
            rest = inner.adjusted(0, 0, -x, 0) if rtl else inner.adjusted(x, 0, 0, 0)
            theme.write(p, rest, word.note, .8 * size, tone, face=FIGURES)


# ---------- small things ----------
class Count(Painted, QWidget):
    """"8/9" in large figures. When everything is found, the highlighter runs over it."""
    PAD = 16                                     # px of the highlighter before and after the figures

    def __init__(self, size=60):
        super().__init__()
        self.value, self.all, self.size_, self.grown = 0, 0, size, 0.0
        self.setFixedHeight(round(1.1 * size))
        self.setMinimumWidth(176)

    def set_count(self, value, all_):
        if (value, all_) == (self.value, self.all):
            return
        self.value, self.all = value, all_
        done = 0 < value == all_
        slide(self, self._grow, self.grown, float(done), 420 if done else 120)
        self.update()

    def _grow(self, value):
        self.grown = value
        self.update()

    def settle(self):
        """The number was here before: no movement."""
        slide(self, self._grow, self.grown, float(0 < self.value == self.all), 0)

    def paint(self, p):
        line = span(self, self.PAD * self.grown, self.width() - 2 * self.PAD * self.grown)
        if self.grown > 0:
            wide = (theme.advance(str(self.value), self.size_, face=FIGURES) + .03 * self.size_ +
                    theme.advance(f"\u200e/{self.all}", .5 * self.size_, face=FIGURES) + 2 * self.PAD)
            high = 1.02 * self.size_
            length = high + (wide - high) * self.grown
            theme.stroke(p, span(self, 0, length, (self.height() - high) / 2, high), "hue")
        done = self.grown > .5
        tones = (theme.BLACK, theme.BLACK) if done else ("ink", "ink3")
        theme.part_of(p, line, self.value, self.all, self.size_, *tones)


class Digits(Painted, QWidget):
    """A number, and a quiet part after it."""

    def __init__(self, width, height=44, size=16):
        super().__init__()
        self.text, self.rest, self.size_ = "", "", size
        self.setFixedSize(width, height)

    def set_text(self, text, rest=""):
        rest = "\u200e" + rest if rest else ""               # from left to right, also in an Arabic window
        if (text, rest) != (self.text, self.rest):
            self.text, self.rest = text, rest
            self.update()

    def paint(self, p):
        length = theme.advance(self.text, self.size_, face=FIGURES)
        x = (self.width() - length - theme.advance(self.rest, self.size_, face=FIGURES)) / 2
        for text, tone in ((self.text, "ink"), (self.rest, "ink3")):
            theme.write(p, QRectF(x, 0, self.width(), self.height()), text, self.size_, tone, face=FIGURES,
                        align=Qt.AlignAbsolute | Qt.AlignLeft)
            x += length


class StateTrack(Painted, QWidget):
    """The five states of the tracker in one row; the present one is marked."""
    STATES = ("SEARCH", "LOCK", "READ", "TRACK", "LOST")

    def __init__(self):
        super().__init__()
        self.state = ""
        self.setFixedHeight(36)
        self.setToolTip(tr("state.tip"))
        self.widths = [theme.advance(tr("state." + s), 14, 500) + 22 for s in self.STATES]
        self.setFixedWidth(round(sum(self.widths)))

    def set_state(self, state):
        if state != self.state:
            self.state = state
            self.update()

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "desk_cell", 10)
        x = 0.0
        for state, width in zip(self.STATES, self.widths):
            area, here = span(self, x, width), state == self.state
            if here:
                theme.block(p, area.adjusted(3, 3, -3, -3), "#C4202F" if state == "LOST" else "mark", 7)
            tone = "on_desk" if not here else theme.WHITE if state == "LOST" else "on_mark"
            theme.write(p, area, tr("state." + state), 14, tone, 500, align=Qt.AlignHCenter)
            x += width


class Facts(Painted, QWidget):
    """Names and values, one line each. A matrix gets a block of its own."""
    LINE, ROW, SIZE = 30, 21, 15                 # px: height of a line, of a row of the matrix, of the figures

    def __init__(self):
        super().__init__()
        self.facts, self.heights = [], []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_facts(self, facts):
        """[(name, value)]"""
        if facts != self.facts:
            self.facts = list(facts)
            self._arrange()
            self.update()

    def _face(self, value):
        """(face, size) of a value: figures for everything that is not Arabic."""
        return (theme.TEXT, 14) if re.search("[\u0600-\u06ff]", value) else (FIGURES, self.SIZE)

    def _arrange(self):
        self.heights = []
        for name, value in self.facts:
            face, size = self._face(value)
            lines = value.count("\n") + 1
            beside = theme.advance(name, 14) + theme.advance(value, size, 600, face) + 12 <= self.width()
            self.heights.append(self.LINE + self.ROW * lines + 14 if lines > 1 else self.LINE if beside else 2 * self.LINE - 8)
        self.setFixedHeight(sum(self.heights) + 2)

    def resizeEvent(self, _):
        self._arrange()

    def paint(self, p):
        y, w, right = 0.0, self.width(), Qt.AlignAbsolute | Qt.AlignRight
        end = Qt.AlignAbsolute | Qt.AlignLeft if right_to_left(self) else right
        for i, ((name, value), height) in enumerate(zip(self.facts, self.heights)):
            if i and "\n" not in self.facts[i - 1][1]:
                p.fillRect(QRectF(0, y, w, 1), theme.color("cell"))
            face, size = self._face(value)
            theme.write(p, QRectF(0, y, w, self.LINE), name, 14, "ink2", 400)
            if "\n" in value:
                box = QRectF(0, y + self.LINE, w, height - self.LINE - 6)
                theme.block(p, box, "cell", 8)
                for r, line in enumerate(value.split("\n")):
                    numbers = line.split()
                    step = (w - 28) / len(numbers)
                    for c, number in enumerate(numbers):
                        place = QRectF(12 + c * step, box.y() + 4 + self.ROW * r, step, self.ROW)
                        theme.write(p, place, "\u200e" + number, 13, "ink", face=FIGURES, align=right)
            else:
                text = QFontMetricsF(theme.font(size, 600, face)).elidedText(value, Qt.ElideMiddle, w)
                if face == FIGURES:
                    text = f"\u200e{text}\u200e"             # "3.9 %" stays "3.9 %" in an Arabic window
                theme.write(p, QRectF(0, y + height - self.LINE, w, self.LINE), text, size, "ink", 600, face, end)
            y += height


class Say(Painted, QWidget):
    """What the machine is doing: one line in the header, so it never covers the sheet. Every sentence
    stays for a moment: the machine is often faster than the eye."""
    STAY = 450                                   # ms

    def __init__(self):
        super().__init__()
        self.icon, self.text, self.shown, self.next = "", "", 0.0, ("", "")
        self.rest = QTimer(self, singleShot=True, interval=self.STAY)
        self.rest.timeout.connect(self._turn)
        self.setFixedHeight(36)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)

    def say(self, icon="", text=""):
        """No text: the line disappears at once."""
        self.next = icon, text
        if not text:
            self.rest.stop()
            slide(self, self._fade, self.shown, 0.0, 0)
        elif not self.rest.isActive():
            self._turn()

    def _turn(self):
        icon, text = self.next
        if not text or (icon, text) == (self.icon, self.text) and self.shown > 0:
            return
        self.rest.start()
        self.icon, self.text = icon, text
        self.setToolTip(text)
        self.updateGeometry()
        slide(self, self._fade, .2, 1.0, 180)

    def _fade(self, value):
        self.shown = value
        self.update()

    def sizeHint(self):
        return QSize(round(theme.advance(self.text, 16, 500)) + 50, 36)

    def minimumSizeHint(self):
        return QSize(36, 36)

    def paint(self, p):
        if self.shown <= 0 or not self.text:
            return
        p.setOpacity(self.shown)
        head = span(self, 0, 36)
        theme.block(p, head, "mark", 10)
        theme.icon(p, self.icon, head.center(), 19, "on_mark" if theme.is_dark() else "hue")
        room = self.width() - 46
        text = QFontMetricsF(theme.font(16, 500)).elidedText(self.text, Qt.ElideRight, room + 2)
        theme.write(p, span(self, 46, max(room, 1)), text, 16, "on_desk", 500)


class Toast(Painted, QWidget):
    """A short message, gone after some seconds. It stands in the header and not over the sheet."""
    SIZE = 40
    shown = Signal(bool)

    def __init__(self, parent, end):
        """end(width): where a message of this width ends, in px from the side where a line starts."""
        super().__init__(parent)
        self.text, self.icon, self.picture, self.on, self.top, self.end = "", "info", None, None, 0, end
        self.setCursor(Qt.PointingHandCursor)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.hide)
        self.hide()

    def show_text(self, text, icon="info", seconds=3.6, picture=None, on=None):
        """picture: a QImage that stands before the text. on: what a click does; else it closes the message."""
        self.text, self.icon, self.picture, self.on = text, icon, picture, on
        width = min(theme.advance(text, 15, 400) + 4, 560)
        tall = theme.height(text, 15, 400, width)
        self.setFixedSize(round(width) + self._head() + 26 + 30 * bool(on), max(self.SIZE, round(tall) + 14))
        self.place()
        self.show()
        self.raise_()
        self.update()
        slide(self, self._drop, -18.0, 0.0, 200)
        self.timer.start(int(1000 * seconds))

    def _head(self):
        """Width of the picture or of the icon."""
        return round(self.SIZE * self.picture.width() / self.picture.height()) if self.picture else self.SIZE

    def _drop(self, value):
        self.move(self.x(), round(self.top + value))

    def place(self):
        self.top, end = 8, self.end(self.width())
        self.move(self.parentWidget().width() - end if right_to_left(self) else end - self.width(), self.top)

    def showEvent(self, event):
        super().showEvent(event)
        self.shown.emit(True)

    def hideEvent(self, event):
        super().hideEvent(event)
        self.shown.emit(False)

    def mouseReleaseEvent(self, _):
        self.hide()
        if self.on:
            self.on()

    def paint(self, p):
        area, head = QRectF(self.rect()), span(self, 0, self._head())
        p.setClipPath(theme.rounded(area))
        p.fillRect(area, theme.color(theme.BLACK))
        if self.picture:
            p.drawImage(QRectF(head.x(), 0, head.width(), self.SIZE), self.picture)
        else:
            theme.block(p, QRectF(head.x() + 5, 5, 30, 30), "hue", 8)
            theme.icon(p, self.icon, QPointF(head.center().x(), 20), 18, theme.BLACK)
        p.setClipping(False)
        if theme.is_dark():                          # black on a dark desk needs an edge
            theme.frame(p, area, "#3A3D45", 1.5)
        if self.on:
            theme.icon(p, "folder", span(self, self.width() - 38, 24).center(), 18, "hue")
        start = head.width() + (12 if self.picture else 6)
        theme.paragraph(p, span(self, start, self.width() - start - 12 - 30 * bool(self.on)), self.text, 15, theme.WHITE, 400)


class Picture(Painted, Warm, Keyed, QAbstractButton):
    """An example: its picture, and the name on a block that lies over the corner."""

    def __init__(self, title, note="", height=150, on=None):
        super().__init__()
        self.title, self.note, self.picture = title, note, None
        self.setFixedHeight(height)
        self.setMinimumWidth(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setText(title)
        if on:
            self.clicked.connect(lambda: on())

    def set_picture(self, image):
        self.picture = image
        self.update()

    def paint(self, p):
        area = whole(self)
        shape = theme.rounded(area)
        p.fillPath(shape, theme.color("stage"))
        if self.picture:
            p.setClipPath(shape)
            k = max(area.width() / self.picture.width(), area.height() / self.picture.height()) * (1 + .06 * self.warm)
            w, h = self.picture.width() * k, self.picture.height() * k
            p.drawImage(QRectF(area.center().x() - w / 2, (area.height() - h) * .38, w, h), self.picture)
            p.setClipping(False)
        warm = max(self.warm, float(self.marked))
        tag = QRectF(0, area.height() - 48, area.width(), 48)
        p.setClipPath(shape)
        p.fillRect(tag, mix("panel", "hue", warm))
        inner, size = span(self, 12, area.width() - 18, tag.y(), 48), 14 if area.width() > 170 else 13
        title = QFontMetricsF(theme.font(size, 600)).elidedText(self.title, Qt.ElideRight, inner.width())
        theme.write(p, inner.adjusted(0, 5, 0, -20), title, size, mix("ink", theme.BLACK, warm), 600)
        theme.write(p, inner.adjusted(0, 25, 0, -5), self.note, 12, mix("ink2", theme.BLACK, warm), 400)


class Timeline(Painted, QWidget):
    """Where we are in the video, in cells. Time runs from left to right in every language."""
    moved = Signal(int)

    def __init__(self, height=44):
        super().__init__()
        self.length, self.position, self.held, self.over = 1, 0, False, None
        self.setFixedHeight(height)
        self.setMinimumWidth(120)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    def _cells(self):
        """(number of cells, the one for the present position)"""
        count = max(8, min(int((self.width() - 32) // 9), self.length))
        return count, round(self.position / max(self.length - 1, 1) * (count - 1))

    def set_position(self, position, length):
        if not self.held:
            before = self._cells()
            self.position, self.length = position, max(length, 1)
            if self._cells() != before:                      # most pictures of a video change nothing here
                self.update()

    def _go(self, x):
        self.position = round(min(1, max(0, (x - 16) / (self.width() - 32))) * (self.length - 1))
        self.update()
        self.moved.emit(self.position)

    def mousePressEvent(self, event):
        self.held = True
        self._go(event.position().x())

    def mouseMoveEvent(self, event):
        self.over = event.position().x()
        if self.held:
            self._go(self.over)
        self.update()

    def mouseReleaseEvent(self, _):
        self.held = False

    def leaveEvent(self, _):
        self.over = None
        self.update()

    def paint(self, p):
        count, here = self._cells()
        step = (self.width() - 32) / count
        for i in range(count):
            x, now = 16 + i * step, i == here
            tall = 24 if now else 16 if self.over is not None and abs(self.over - x - step / 2) < 1.6 * step else 10
            theme.block(p, QRectF(x, (self.height() - tall) / 2, max(2, step - 2.5), tall),
                        "ink" if now else "hue" if i < here else "over", 2)


class Key(Painted, QWidget):
    """A key of the keyboard."""

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.setFixedSize(max(34, round(theme.advance(text, 14, 600)) + 22), 32)

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "panel", 8)
        theme.write(p, QRectF(self.rect()), self.text, 14, "ink", 600, align=Qt.AlignHCenter)


def dashes(painter, area, tone, width=2.0):
    """A dashed outline: something will be here."""
    pen = QPen(theme.color(tone), width)
    pen.setDashPattern([3, 3])
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(area).adjusted(1, 1, -1, -1), 5, 5)
