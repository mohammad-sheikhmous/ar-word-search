"""New sheet: words in, a printed page out, checked by the program itself."""
import math
import os
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QPen
from PySide6.QtWidgets import QFileDialog, QLineEdit, QWidget

from ar_wordsearch import arabic

from .. import maker, sheet_print, texts, theme
from ..engine import CLOSING
from ..session import one_language, shown_path
from ..solver import Solved
from ..stage import DROP, paper_shadow
from ..texts import tr
from ..theme import EDGE, FIGURES
from ..widgets import Button, Painted, Segments, Switch, WordEditor, card, column, drop_menu, label, plain, row, slide, span
from .solve import SIDE

ACTIONS = 300                                    # px: width of the blocks beside the paper


class Check(QThread):
    """The program reads the new sheet like any other picture."""
    done = Signal(object, object, int)           # the sheet, {cell: read right?} or None, words found

    def __init__(self, sheet, picture, free_path):
        super().__init__()
        self.sheet, self.picture, self.free_path = sheet, picture, free_path

    def run(self):
        solved, right = Solved(self.picture, self.sheet.words, self.free_path), None
        if solved.matrix and len(solved.matrix) == self.sheet.size:
            right = {(r, c): a == b for r, (read, true) in enumerate(zip(solved.matrix, self.sheet.letters))
                     for c, (a, b) in enumerate(zip(read, true))}
        self.done.emit(self.sheet, right, sum(bool(h) for h in solved.hits.values()))


class Eye(Painted, QWidget):
    """What the machine makes of the sheet: one cell for every letter, filled when it is read right."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(214)
        self.grown, self.waiting = 1.0, True
        self.show_result(None, None, 0, 1)

    def show_result(self, sheet, right, found, expected, waiting=False):
        self.sheet, self.right, self.found, self.expected, self.waiting = sheet, right, found, expected, waiting
        if right:
            slide(self, self._grow, 0.0, 1.0, 700)
        self.update()

    def _grow(self, value):
        self.grown = value
        self.update()

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "panel")
        theme.write(p, span(self, 16, self.width() - 32, 12, 26), tr("make.check"), 16, "ink", 600)
        n = self.sheet.size if self.sheet else 12
        side, gap = 126, 2 if n < 14 else 1
        board = span(self, 16, side, 46, side)
        step = (side + gap) / n
        reach = self.grown * n * n                                       # it reads letter after letter
        for r in range(n):
            for c in range(n):
                tone = "over"
                if self.right and r * n + (n - 1 - c if self.sheet.arabic else c) < reach:
                    tone = "hue" if self.right[r, c] else "ink"
                p.fillRect(QRectF(board.x() + c * step, 46 + r * step, step - gap, step - gap), theme.color(tone))
        text = tr("make.checking") if self.waiting else "" if self.right else tr("make.unread")
        if text:
            theme.paragraph(p, span(self, 158, self.width() - 170, 46, side), text, 15, "ink2", 400)
        elif self.right:
            for i, (name, value, all_) in enumerate((("make.letters", sum(self.right.values()), n * n),
                                                     ("make.found", self.found, self.expected))):
                y = 42 + 66 * i
                theme.part_of(p, span(self, 158, self.width() - 170, y, 42), value, all_, 32, "ink", "ink3")
                theme.write(p, span(self, 158, self.width() - 166, y + 38, 22), tr(name), 13, "ink2", 400)
        if self.sheet and self.sheet.decoys and not text:
            words = " ".join(tr("make.decoy_is", word=word) for word in self.sheet.decoys)
            theme.write(p, span(self, 16, self.width() - 24, 180, 24), words, 13, "ink2", 400)


class Directions(Segments):
    """The directions of the words, drawn as rays from the middle of a cell."""

    def __init__(self, right_to_left_, on):
        self.arabic = right_to_left_
        super().__init__([(v, tr("make." + v), "") for v in ("easy", "medium", "hard")], "medium", 76, on, "paper", True)

    def draw(self, p, option, area, tone):
        key, text, _ = option
        middle = QPointF(area.center().x(), area.top() + 28)
        for dr, dc in maker.directions(key, self.arabic):
            way = QPointF(dc, dr) / math.hypot(dr, dc)
            p.setPen(QPen(theme.color(tone), 4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(middle + 6 * way, middle + 17 * way)
        p.fillRect(QRectF(middle.x() - 2.5, middle.y() - 2.5, 5, 5), theme.color(tone))
        theme.write(p, area.adjusted(0, 50, 0, -4), text, 13, tone, 600, align=Qt.AlignHCenter)


class Page(Painted, QWidget):
    """The sheet of paper on the desk."""

    def __init__(self):
        super().__init__()
        self.sheet = None
        self.setMinimumWidth(320)

    def set_sheet(self, sheet):
        self.sheet = sheet
        self.update()

    def paint(self, p):
        h = self.height() - 28
        w = min(self.width() - 40, h * sheet_print.WIDTH / sheet_print.HEIGHT)
        h = w * sheet_print.HEIGHT / sheet_print.WIDTH
        paper = QRectF(round((self.width() - w) / 2), 14, round(w), round(h))
        shadow = paper_shadow(round(w), round(h))
        p.drawImage(paper.center() - QPointF(shadow.width() / 2, shadow.height() / 2 - DROP), shadow)
        p.fillRect(paper, Qt.white)
        if self.sheet:
            sheet_print.draw(p, self.sheet, paper)


class MakePage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_, self.session = window, window.session
        self.sheet = self.check = None
        self.seed, self.old = random.randrange(10 ** 6), []

        self.words = WordEditor("make")
        self.words.setPlaceholderText(tr("words.hint"))
        ready = Button(tr("make.theme"), "", "plain", height=34, size=14, tail="down")
        menu = drop_menu(ready, "make")
        for language in (("ar", "en") if texts.language() == "ar" else ("en", "ar")):
            menu.addAction({"ar": "العربية", "en": "English"}[language]).setEnabled(False)
            for name in maker.THEMES[language]:
                menu.addAction(tr("make.theme." + name), lambda v=language, n=name: self.use_theme(v, n))
        ready.setMenu(menu)
        self.title = QLineEdit()
        self.title.setAccessibleName(tr("make.title"))
        self.title.setFixedHeight(40)
        self.title.setStyleSheet(theme.field_style("make"))
        self.warning = label("", "small", wrap=True)
        self.warning.setStyleSheet(f"color: {theme.color('bad').name()}; font-weight: 600;")
        words = card(column(row(label(tr("make.words"), "head"), None, ready), self.words, self.warning,
                            row(label(tr("make.title"), "quiet"), self.title, gap=12), margins=(16, 12, 16, 14)))
        self.size = Segments([(str(n), str(n), "") for n in maker.SIZES], "12", 38, self.later, "paper", True, 16, FIGURES)
        self.level = Directions(texts.language() == "ar", self.later)
        self.free = Switch(tr("make.free"), self.later)
        self.decoy = Switch(tr("make.decoy"), self.later, True)
        shuffle = Button(tr("make.shuffle"), "dice", "main", on=self.shuffle, height=48, size=16)
        choices = card(column(self.free, self.decoy, gap=2, margins=(6, 6, 6, 6)))
        options = plain(column(words, self.named("make.size", self.size), self.named("make.level", self.level), choices,
                               shuffle), SIDE)
        options.layout().setStretch(0, 1)

        self.page, self.eye = Page(), Eye()
        actions = plain(column(
            self.eye, Button(tr("make.play"), "game", "play", on=self.play, height=48, wide=True),
            Button(tr("solve.inspect"), "lab", "lab", on=self.inspect, height=48, wide=True), None,
            Button(tr("make.print"), "print", "main", on=self.print_page, height=46, wide=True, tail=None),
            Button(tr("make.pdf"), "sheet", "main", on=self.save_pdf, height=46, wide=True, tail="download"),
            Button(tr("make.png"), "image", "main", on=self.save_png, height=46, wide=True, tail="download")), ACTIONS)
        self.setLayout(row(options, self.page, actions, margins=(EDGE, 0, EDGE, EDGE)))
        self.layout().setStretch(1, 1)

        self.wait = QTimer(self, singleShot=True, interval=350)
        self.wait.timeout.connect(self.make)
        self.words.textChanged.connect(self.later)
        self.title.textChanged.connect(self.later)
        self.use_theme(texts.language(), "vision")

    @staticmethod
    def named(name, widget):
        """A choice with its name above it, on the desk."""
        text = label(tr(name), "head")
        text.setStyleSheet(f"color: {theme.color('on_desk').name()};")
        text.setFixedHeight(28)
        return column(text, widget, gap=0)

    # ---------- the sheet ----------
    def use_theme(self, language, name):
        words = maker.THEMES[language][name]
        self.words.setPlainText("\n".join(words[:9]))
        self.title.setText(texts.TEXTS["make.title_text"][texts.LANGUAGES.index(language)])

    def later(self, *_):
        """Wait until the typing stops."""
        self.wait.start()

    def shuffle(self):
        self.seed += 1
        self.make()

    def make(self):
        """A new sheet from the settings. The same settings give the same sheet."""
        words = [w for w in map(maker.clean, self.words.toPlainText().splitlines()) if w]
        problem = ("make.no_words" if not words else "words.mixed" if not one_language(words) else "")
        if not problem:
            decoys = []
            if self.decoy.isChecked():                   # from the ready lists of the same language
                language = "ar" if arabic.is_arabic(words) else "en"
                ready = [w for group in maker.THEMES[language].values() for w in group if w not in words]
                decoys = [random.Random(self.seed).choice(ready)]
            try:
                self.sheet = maker.make(words, int(self.size.value), self.level.value, decoys, self.free.isChecked(),
                                        self.seed, self.title.text().strip())
            except maker.NoRoom:
                problem = "make.no_room"
        self.warning.setText(tr(problem) if problem else "")
        self.warning.setVisible(bool(problem))
        if problem:
            return
        self.page.set_sheet(self.sheet)
        self.level.arabic = self.sheet.arabic
        self.level.update()
        self.test()

    def test(self):
        if not self.isVisible():
            return
        self.eye.show_result(self.sheet, None, 0, 0, waiting=True)
        if self.check is not None:
            self.old = [c for c in self.old if c.isRunning()] + [self.check]
        self.check = Check(self.sheet, sheet_print.to_picture(self.sheet), self.free.isChecked())
        self.check.done.connect(self.tested)
        self.check.start()

    def tested(self, sheet, right, found):
        if sheet is self.sheet:
            self.eye.show_result(sheet, right, found, len(sheet.words) - len(sheet.decoys))

    # ---------- what to do with it ----------
    def play(self):
        self.window_.new_game().play_sheet(self.sheet, self.free.isChecked())

    def inspect(self):
        self.session.set_words(self.sheet.words, "", self.free.isChecked())
        self.window_.inspect(dict(frame=sheet_print.to_picture(self.sheet), name=self.sheet.title or tr("nav.make"), live=None))

    def _save(self, title, ending):
        path, _ = QFileDialog.getSaveFileName(self, tr(title), "sheet" + ending, f"*{ending}")
        return path if not path or path.lower().endswith(ending) else path + ending

    def _write_words(self, path):
        """The word list goes next to the page: then the program finds it by itself."""
        words = os.path.splitext(path)[0] + ".txt"
        with open(words, "w", encoding="utf-8") as f:
            f.write("\n".join(self.sheet.words) + "\n")
        self.window_.toast(tr("msg.saved", path=shown_path(path)) + " " +
                           tr("make.saved_words", name=os.path.basename(words)), "good")

    def save_png(self):
        path = self._save("make.png", ".png")
        if path:
            self._finish(path, sheet_print.to_image(self.sheet, 2480).save(path))

    def save_pdf(self):
        path = self._save("make.pdf", ".pdf")
        if path:
            self._finish(path, sheet_print.to_pdf(self.sheet, path))

    def _finish(self, path, ok):
        try:
            if not ok:
                raise OSError
            self._write_words(path)
        except OSError:
            self.window_.toast(tr("msg.save_failed"), "warn")

    def print_page(self):
        from PySide6.QtPrintSupport import QPrintDialog, QPrinter
        printer = QPrinter(QPrinter.HighResolution)
        if QPrintDialog(printer, self).exec():
            sheet_print.to_printer(self.sheet, printer)

    def enter(self):
        if self.sheet is None:
            self.make()
        elif self.eye.sheet is not self.sheet:
            self.test()

    def close_page(self):
        self.wait.stop()
        for check in self.old + [self.check]:
            if check is not None:
                check.wait(CLOSING)
