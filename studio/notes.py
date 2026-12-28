"""Numbers and short texts over the pictures of the lab. The pictures themselves hold no text: it is
written over them in the type of the application, so it is sharp however far a picture is enlarged."""
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter

from . import theme


@dataclass
class Note:
    """text: a number stands in a circle, anything longer in a small block. x, y: its middle, in px of
    the picture. tone: BGR."""
    text: str
    x: float
    y: float
    tone: tuple


def paint(painter, notes, place, k=1.0):
    """place(x, y) gives the point for a place in the picture. k: how large the notes are."""
    for note in notes:
        middle, high = place(note.x, note.y), 26 * k
        size = 14 * k
        wide = high if len(note.text) < 3 else theme.advance(note.text, size, face=theme.FIGURES) + 20 * k
        box = QRectF(middle.x() - wide / 2, middle.y() - high / 2, wide, high)
        theme.block(painter, box, theme.bgr(note.tone), high / 2 if wide == high else 8 * k)
        theme.write(painter, box, f"\u200e{note.text}", size, theme.BLACK, face=theme.FIGURES, align=Qt.AlignHCenter)


def written(picture, notes):
    """The picture (BGR) with its notes, for a file."""
    if not notes:
        return picture
    out = picture.copy()
    h, w = out.shape[:2]
    p = QPainter(image := QImage(out.data, w, h, 3 * w, QImage.Format_BGR888))
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
    paint(p, notes, QPointF, max(1.0, max(w, h) / 760))
    p.end()
    del image                                # it only borrowed the memory of the picture
    return out
