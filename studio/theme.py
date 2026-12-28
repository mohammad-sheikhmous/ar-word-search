"""Colours, type, icons and everything that is painted the same way on all pages.

The look comes from the subject: paper on a desk, black letters, and a highlighter. Every page has
the colour of one highlighter. It is strong only where something is marked: the answers, what is
chosen, the way to another page. The desk has the same colour in a pale tone, and the paper on it is
white. So the eye rests, and the marks of the sheet are the strongest thing on the screen.

There are two looks, by day and at night. At night the light is off: the same desk is deep and dark,
the paper is black, and the highlighters are as bright as before."""
import json
import os
import re
from functools import lru_cache

from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap,
                           QTextLayout, QTextOption)
from PySide6.QtSvg import QSvgRenderer

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
TEXT, TITLE, FIGURES, LETTERS = "text", "title", "figures", "letters"       # what is written
# One typeface for the whole application. Its letters were designed for the squares of a cube, so they
# stand well in cells, and its Arabic and Latin belong together. Only the sheets have another one, see
# sheet_print.py. Family, weight (None: as asked for), height of the middle of the letters over their line.
FACES = {TEXT: ("Rubik", None, .29), TITLE: ("Rubik", 800, .3), FIGURES: ("Rubik", 600, .35), LETTERS: ("Readex Pro", 600, .35)}
FILES = ("Rubik", "ReadexPro-SemiBold")

SLIT, RADIUS, EDGE = 8, 11, 12               # px: between two blocks, their corners, around the page
BLACK, WHITE, FAINT = "#17191E", "#FFFFFF", "#A9ADB6"       # faint: quiet text on a dark block
HUES = dict(home="#FFD21F", solve="#5DB0FF", play="#FFA32E", lab="#4FD08A", make="#FF8F86", settings="#FFD21F")
# the same colours for the desk by day and at night, and so dark that they can be read on white paper
DAYS = dict(home="#FFE07A", solve="#D0E7FD", play="#FFE6C5", lab="#CFEFDC", make="#FFE1DD", settings="#FFEFBA")
NIGHTS = dict(home="#2A2719", solve="#1C2D3F", play="#30271D", lab="#1A2F2A", make="#33262A", settings="#2A2719")
DEEPS = dict(home="#7D5F00", solve="#0F62B5", play="#A04F00", lab="#0B7040", make="#BC3730", settings="#7D5F00")
THEMES = {
    "light": dict(panel=WHITE, ink=BLACK, ink2="#50555F", ink3="#6C727D", bad="#C4202F"),
    "dark": dict(panel=BLACK, ink="#F1F1ED", ink2="#B9BCC3", ink3="#8F939C", bad="#FF7A7F"),
}
_now = dict(THEMES["light"], name="light", page="home")


def mixed(a, b, t):
    """A colour between two others, t = 0..1, as "#rrggbb"."""
    a, b = QColor(a), QColor(b)
    return QColor(*(round(x + (y - x) * t) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


def use(name):
    """Choose "light" or "dark" for everything that is painted from now on."""
    _now.update(THEMES[name], name=name)
    enter(_now["page"])


def enter(page):
    """The colours of this page, by day or at night."""
    dark, hue = is_dark(), HUES[page]
    desk, ink = (NIGHTS if dark else DAYS)[page], _now["ink"]
    cell, over = cells(page)
    _now.update(
        page=page, hue=hue, desk=desk, on_desk=ink, cell=cell, over=over,
        accent=hue if dark else DEEPS[page],                                       # the colour of the page as text
        mark=hue if dark else BLACK, on_mark=BLACK if dark else WHITE,             # chosen, on the desk
        stage=mixed(BLACK, "#000000", .4) if dark else mixed(desk, ink, .085),     # around a picture
        stage_cell=mixed(BLACK, "#000000", .22) if dark else mixed(desk, ink, .055))


def cells(page):
    """A quiet cell on the paper of this page, and the same under the mouse."""
    if is_dark():
        return mixed(_now["panel"], _now["ink"], .1), mixed(_now["panel"], _now["ink"], .2)
    return mixed(DAYS[page], WHITE, .5), mixed(DAYS[page], HUES[page], .15)


def is_dark():
    return _now["name"] == "dark"


def page_hue(page):
    return QColor(HUES[page])


def color(name, alpha=1.0):
    """A colour by its name, or any "#rrggbb". A QColor stays as it is."""
    if isinstance(name, QColor):
        return name
    if name == "desk_cell":                  # a quiet cell that lies on the desk
        c = QColor(_now["on_desk"] if is_dark() else WHITE)
        c.setAlphaF(.12 if is_dark() else .5)
        return c
    c = QColor(_now.get(name, name))
    c.setAlphaF(alpha)
    return c


def bgr(value, alpha=1.0):
    """A colour of OpenCV (blue, green, red)."""
    c = QColor(int(value[2]), int(value[1]), int(value[0]))
    c.setAlphaF(alpha)
    return c


# ---------- type ----------
def load_fonts():
    """The fonts lie in the project, so every computer shows the same."""
    for name in FILES:
        QFontDatabase.addApplicationFont(os.path.join(ASSETS, name + ".ttf"))


@lru_cache(maxsize=512)
def _font(size, weight, face, struck):
    family, own, _ = FACES[face]
    f = QFont(family)
    f.setPixelSize(size)
    f.setWeight(QFont.Weight(own or weight))
    f.setStrikeOut(struck)
    if face == FIGURES:
        f.setFeature(QFont.Tag("tnum"), 1)       # all digits have the same width, so a clock does not tremble
    return f


def font(size, weight=400, face=TEXT, struck=False):
    return _font(max(1, round(size)), weight, face, struck)


@lru_cache(maxsize=2048)
def advance(text, size, weight=400, face=TEXT):
    """Width of a text in px."""
    return QFontMetricsF(font(size, weight, face)).horizontalAdvance(text)


@lru_cache(maxsize=512)
def lift(size, face=TEXT, weight=400):
    """px between the middle of a line and the middle of its letters."""
    metrics = QFontMetricsF(font(size, weight, face))
    return (metrics.ascent() - metrics.descent()) / 2 - FACES[face][2] * size


def write(painter, area, text, size, tone="ink", weight=500, face=TEXT, align=Qt.AlignLeft, struck=False):
    """One line of text. Its letters, not its line, stand in the middle of the height of an area.
    align: AlignLeft is where a line starts (the right side in Arabic), AlignRight where it ends."""
    painter.setFont(font(size, weight, face, struck))
    painter.setPen(color(tone))
    painter.drawText(QRectF(area).translated(0, -lift(size, face, weight)), align | Qt.AlignVCenter | Qt.TextDontClip, text)


def _lines(text, size, weight, width, align=Qt.AlignLeft):
    """A text broken into lines with room between them: (the lines, their height). Arabic needs more of
    it than the typeface has by itself."""
    layout = QTextLayout(text, font(size, weight))
    option = QTextOption(align)
    option.setTextDirection(Qt.RightToLeft if re.search("[\u0600-\u06ff]", text) else Qt.LeftToRight)
    option.setWrapMode(QTextOption.WordWrap)
    layout.setTextOption(option)
    layout.beginLayout()
    y, pitch = 0.0, 1.5 * size
    while (line := layout.createLine()).isValid():
        line.setLineWidth(width)
        line.setPosition(QPointF(0, y + (pitch - line.height()) / 2))
        y += pitch
    layout.endLayout()
    return layout, y


def height(text, size, weight, width):
    """px that paragraph() needs."""
    return _lines(text, size, weight, width)[1]


def paragraph(painter, area, text, size, tone="ink", weight=500, align=Qt.AlignLeft):
    """A text of several lines, in the middle of the height of an area. align: see write()."""
    if painter.layoutDirection() == Qt.RightToLeft:              # Qt does not turn this one around by itself
        align = {Qt.AlignLeft: Qt.AlignRight, Qt.AlignRight: Qt.AlignLeft}.get(align, align)
    layout, high = _lines(text, size, weight, area.width(), align)
    painter.setPen(color(tone))
    layout.draw(painter, QPointF(area.x(), area.y() + (area.height() - high) / 2))


@lru_cache(maxsize=32)
def outline(text):
    """A word in the solid letters of the title: (its shape, the rectangle around it)."""
    path = QPainterPath()
    path.addText(0, 0, font(200, face=TITLE), text)
    path.setFillRule(Qt.WindingFill)             # letters that are joined lie over each other
    return path, path.boundingRect()


def title(painter, area, text, tone, starts_right):
    """This word, as large as the area allows. It stands on the lower edge, and its ink begins
    exactly at the side where a line starts."""
    path, ink = outline(text)
    k = min(area.width() / ink.width(), area.height() / ink.height())
    painter.save()
    painter.translate(area.right() - k * ink.right() if starts_right else area.left() - k * ink.left(),
                      area.bottom() - k * ink.bottom())
    painter.scale(k, k)
    painter.fillPath(path, color(tone))
    painter.restore()


def part_of(painter, area, value, whole, size, tone, quiet):
    """"8/9" with a large 8; both stand on one line. A fraction runs from left to right in every
    language; it stands at the side where a line starts. Returns the place that it takes."""
    big, rest, small = str(value), f"\u200e/{whole}", .5 * size
    first, second = advance(big, size, face=FIGURES), advance(rest, small, face=FIGURES)
    wide, left = first + .03 * size + second, Qt.AlignAbsolute | Qt.AlignLeft
    x = area.right() - wide if painter.layoutDirection() == Qt.RightToLeft else area.x()
    write(painter, QRectF(x, area.y(), first, area.height()), big, size, tone, face=FIGURES, align=left)
    write(painter, QRectF(x + first + .03 * size, area.y() + _down(size, small), second, area.height()), rest, small, quiet,
          face=FIGURES, align=left)
    return QRectF(x, area.y(), wide, area.height())


def _down(large, small):
    """px by which small figures must be lower to stand on the same line as large ones beside them."""
    return FACES[FIGURES][2] * (large - small)


def numbers(painter, x, area, text, unit, size, tone, unit_tone="ink3"):
    """A measurement with its unit, written from left to right. Returns where it ends."""
    left = Qt.AlignAbsolute | Qt.AlignLeft
    write(painter, QRectF(x, area.y(), 400, area.height()), text, size, tone, face=FIGURES, align=left)
    x += advance(text, size, face=FIGURES)
    if unit:
        small = round(.62 * size)
        write(painter, QRectF(x + .18 * size, area.y() + _down(size, small), 200, area.height()), unit, small, unit_tone,
              face=FIGURES, align=left)
        x += .18 * size + advance(unit, small, face=FIGURES)
    return x


# ---------- icons ----------
@lru_cache(maxsize=1)
def _shapes():
    """Made for this application: solid blocks cut by slits, like the squares of a grid."""
    with open(os.path.join(ASSETS, "icons.json"), encoding="utf-8") as f:
        return json.load(f)


def pixmap(name, tone, size, ratio=1.0):
    """An icon in one colour. The shapes are drawn on a square of 24 x 24."""
    return _pixmap(name, color(tone).name(), round(size), ratio)


@lru_cache(maxsize=512)
def _pixmap(name, tone, size, ratio):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{tone}" fill-rule="evenodd">'
           f'{_shapes()[name].replace("@", tone)}</svg>')
    out = QPixmap(round(size * ratio), round(size * ratio))
    out.fill(Qt.transparent)
    painter = QPainter(out)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    out.setDevicePixelRatio(ratio)
    return out


def icon(painter, name, middle, size, tone):
    """Paint an icon around a point."""
    ratio = painter.device().devicePixelRatioF() * max(1.0, painter.worldTransform().m11())     # sharp also when enlarged
    painter.drawPixmap(QPointF(round(middle.x() - size / 2), round(middle.y() - size / 2)), pixmap(name, tone, size, ratio))


# ---------- painting ----------
def block(painter, area, tone, radius=RADIUS):
    """A solid block."""
    painter.setPen(Qt.NoPen)
    painter.setBrush(color(tone))
    painter.drawRoundedRect(QRectF(area), radius, radius)


def frame(painter, area, tone, width=2.0, radius=RADIUS):
    """Only the outline, inside of the area."""
    painter.setPen(QPen(color(tone), width))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(area).adjusted(width / 2, width / 2, -width / 2, -width / 2), radius, radius)


def stroke(painter, rect, tone, alpha=1.0):
    """A stroke of the highlighter: a thick line with round ends."""
    rect = QRectF(rect)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color(tone, alpha))
    painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)


def rounded(rect, radius=RADIUS):
    path = QPainterPath()
    path.addRoundedRect(QRectF(rect), radius, radius)
    return path


def logo(painter, x, y, size, tone, mark):
    """Nine letters, and the stroke that has found three of them."""
    slit = .06 * size
    cell = (size - 2 * slit) / 3
    for r in range(3):
        for c in range(3):
            block(painter, QRectF(x + c * (cell + slit), y + r * (cell + slit), cell, cell), tone, .05 * size)
    painter.setPen(QPen(color(mark), .74 * cell, Qt.SolidLine, Qt.RoundCap))
    painter.drawLine(QPointF(x + cell / 2, y + cell / 2), QPointF(x + size - cell / 2, y + size - cell / 2))


# ---------- the standard controls ----------
def style_sheet():
    t = _now
    return f"""
* {{ font-family: "{FACES[TEXT][0]}"; font-size: 14px; color: {t['ink']}; outline: 0; }}
QDialog {{ background: {t['panel']}; }}
QFrame[card="true"] {{ background: {t['panel']}; border: 0; border-radius: {RADIUS}px; }}
QLabel {{ background: transparent; }}
QLabel[role="title"] {{ font-size: 22px; font-weight: 700; }}
QLabel[role="head"] {{ font-size: 16px; font-weight: 600; }}
QLabel[role="text"] {{ font-size: 15px; }}
QLabel[role="quiet"] {{ color: {t['ink2']}; }}
QLabel[role="small"] {{ color: {t['ink2']}; font-size: 13px; }}
QToolTip {{ background: {BLACK}; color: {WHITE}; border: 0; padding: 6px 10px; font-size: 13px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 0; }}
QScrollBar::handle {{ background: {t['ink3']}; border-radius: 4px; margin: 2px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {t['ink']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none;
    border: 0; width: 0; height: 0; }}
"""


def field_style(page=None):
    """A place to write in, in the colours of its page. None: of the present one."""
    page = page or _now["page"]
    cell = cells(page)[0]
    return f"""
QLineEdit, QTextEdit {{ background: {cell}; border: 2px solid {cell}; border-radius: 9px; padding: 5px 10px;
    font-size: 15px; selection-background-color: {HUES[page]}; selection-color: {BLACK}; }}
QLineEdit:focus, QTextEdit:focus {{ border-color: {HUES[page] if is_dark() else DEEPS[page]}; }}
QTextEdit > QWidget {{ background: transparent; }}
"""


def menu_style(page):
    """A dark block with the highlighter of its page."""
    return f"""
QMenu {{ background: {BLACK}; border: 1px solid #3A3D45; border-radius: {RADIUS}px; padding: 7px; }}
QMenu::item {{ color: {WHITE}; font-size: 15px; font-weight: 500; padding: 9px 18px; border-radius: 7px; }}
QMenu::item:selected {{ background: {HUES[page]}; color: {BLACK}; }}
QMenu::item:disabled {{ color: {FAINT}; font-size: 13px; padding-top: 10px; padding-bottom: 4px; }}
QMenu::separator {{ height: 1px; background: #3A3D45; margin: 6px 8px; }}
"""


def dark_title_bar(window):
    """Windows 10 and 11 draw the title bar in the colours of the theme when they are asked."""
    try:
        import ctypes
        value = ctypes.c_int(int(is_dark()))
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(window.winId()), 20, ctypes.byref(value), 4)
    except (AttributeError, OSError):
        pass                                     # not Windows, or an old version


enter("home")
