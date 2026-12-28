"""Draws a Sheet (maker.py) on an A4 page: on the screen, as a picture, as PDF or on the printer."""
import cv2 as cv
import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen

from . import theme
from .texts import TEXTS, LANGUAGES

WIDTH, HEIGHT = 1240, 1754                # A4 with 150 dots per inch; all sizes below are in these dots
SIDE, LEFT, TOP = 1000, 120, 270          # the grid
FRAME = 9                                 # the black line around it, which the program looks for
# The letters are set in Readex Pro. It is not one of the fonts of the templates, and still the program
# read all 13560 letters on 45 random sheets of each language.


def centred(letter, size, x, y):
    """The outline of a letter, with the middle of its ink exactly at (x, y)."""
    path = QPainterPath()
    path.addText(0, 0, theme.font(size, 600, theme.LETTERS), letter)
    box = path.boundingRect()
    path.translate(x - box.center().x(), y - box.center().y())
    return path


def draw(painter, sheet, area):
    """The whole page into a rectangle."""
    language = "ar" if sheet.arabic else "en"
    ink, k = QColor(12, 12, 14), area.width() / WIDTH
    painter.save()
    painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
    painter.translate(area.topLeft())
    painter.scale(k, k)
    size = min(76, 76 * (WIDTH - 200) / max(1, theme.advance(sheet.title, 76, 700)))        # a long title gets smaller
    theme.write(painter, QRectF(60, 100, WIDTH - 120, 130), sheet.title, size, ink, 700, align=Qt.AlignHCenter)
    painter.setPen(QPen(ink, FRAME, Qt.SolidLine, Qt.SquareCap, Qt.MiterJoin))
    painter.drawRect(QRectF(LEFT - FRAME, TOP - FRAME, SIDE + 2 * FRAME, SIDE + 2 * FRAME))
    cell = SIDE / sheet.size
    painter.setPen(Qt.NoPen)
    painter.setBrush(ink)
    for r, line in enumerate(sheet.letters):
        for c, letter in enumerate(line):
            painter.drawPath(centred(letter, .6 * cell, LEFT + (c + .5) * cell, TOP + (r + .5) * cell))
    _draw_words(painter, sheet, language, ink)
    painter.restore()


def _draw_words(painter, sheet, language, ink):
    """The list under the grid, in three columns; it starts on the right for Arabic."""
    top = TOP + SIDE + 74
    # absolute: else Qt would turn it around once more in the Arabic windows
    side = Qt.AlignAbsolute | (Qt.AlignRight if sheet.arabic else Qt.AlignLeft)
    painter.setPen(ink)
    painter.setFont(theme.font(34, 700))
    painter.drawText(QRectF(LEFT, top, SIDE, 50), side | Qt.AlignVCenter,
                     TEXTS["make.list_text"][LANGUAGES.index(language)])
    rows = -(-len(sheet.words) // 3)
    step = min(58, (HEIGHT - top - 130) / max(rows, 1))
    painter.setFont(theme.font(min(35, .7 * step), 500))
    for i, word in enumerate(sheet.words):
        column = i // rows
        x = LEFT + SIDE - (column + 1) * SIDE / 3 if sheet.arabic else LEFT + column * SIDE / 3
        painter.drawText(QRectF(x, top + 66 + i % rows * step, SIDE / 3, step), side | Qt.AlignVCenter, word)


def to_image(sheet, width=WIDTH):
    image = QImage(width, round(width * HEIGHT / WIDTH), QImage.Format_RGB32)
    image.fill(Qt.white)
    painter = QPainter(image)
    draw(painter, sheet, QRectF(image.rect()))
    painter.end()
    return image


def to_picture(sheet, words=True):
    """The page as a picture of OpenCV (BGR). words=False: it ends under the grid. That is for playing:
    the window has its own word list, and the letters can be larger."""
    image = to_image(sheet)
    data = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    return cv.cvtColor(data[:None if words else TOP + SIDE + 70, :image.width()], cv.COLOR_BGRA2BGR)


def to_pdf(sheet, path):
    """False when the file cannot be written."""
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter)
    painter = QPainter()
    if not painter.begin(writer):
        return False
    draw(painter, sheet, QRectF(0, 0, writer.width(), writer.height()))
    return painter.end()


def to_printer(sheet, printer):
    printer.setPageSize(QPageSize(QPageSize.A4))
    printer.setFullPage(True)
    painter = QPainter(printer)
    draw(painter, sheet, QRectF(printer.paperRect(printer.Unit.DevicePixel)))
    painter.end()
