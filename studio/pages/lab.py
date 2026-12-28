"""Lab: every step from the photo to the drawing on the paper, with its pictures, numbers and time."""
import os

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QFileDialog, QStackedLayout, QWidget

from ar_wordsearch.search import reader

from .. import examples, notes, theme
from ..engine import CLOSING
from ..media import PICTURES, VIDEOS, Media, read_picture
from ..opening import Opening
from ..pipeline import Pipeline
from ..report_page import save_report
from ..session import shown_path
from ..stage import Stage, to_image
from ..texts import tr
from ..theme import EDGE, FIGURES
from ..widgets import (Button, Digits, Facts, Painted, Segments, SourceButton, Switch, Timeline, bar, card, clear, column,
                       dashes, drop_menu, label, plain, right_to_left, row, scrolling, span)
from .solve import file_filter

SIDE, KEYS = 344, 44                             # px: width of the explanation, height of the keys


class Worker(QThread):
    """Runs a Pipeline and hands over its steps one after another."""
    step = Signal(object, object)                  # the pipeline, the step

    def __init__(self, pipeline):
        super().__init__()
        self.pipeline, self.stopping = pipeline, False

    def run(self):
        reader(self.pipeline.words).warm_up()      # building the templates is no part of the time
        for step in self.pipeline.run():
            if self.stopping:
                return
            for view in step.views:                # done here, so the window does not wait for it
                view.shown = to_image(view.image)
                view.shown_before = None if view.before is None else to_image(view.before)
            self.step.emit(self.pipeline, step)


class Strip(Painted, QWidget):
    """All steps as a film: the task of the course above, its time below. The bar under a picture shows
    how much of the whole time this step takes."""
    chosen = Signal(int)
    GAP, GROUP, TOP, PICTURE = 6, 14, 34, 46

    def __init__(self):
        super().__init__()
        self.steps, self.value, self.over, self.expected = [], 0, None, 15
        self.setFixedHeight(self.TOP + self.PICTURE + 32)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    def set_steps(self, steps, expected):
        self.steps, self.expected = steps, max(expected, len(steps))
        self.update()

    def set_value(self, i):
        self.value = i
        self.update()

    def _groups(self):
        """How many times the task changes before each step."""
        out, count = [], 0
        for i, step in enumerate(self.steps):
            count += i > 0 and step.task != self.steps[i - 1].task
            out.append(count)
        return out + [count] * (self.expected - len(out))

    def _boxes(self):
        groups = self._groups()
        tile = (self.width() - 28 - (self.expected - 1) * self.GAP - 4 * self.GROUP) / self.expected
        return [span(self, 14 + i * (tile + self.GAP) + group * self.GROUP, tile, self.TOP, self.PICTURE)
                for i, group in enumerate(groups)]

    def _at(self, pos):
        return next((i for i, box in enumerate(self._boxes()[:len(self.steps)])
                     if box.adjusted(-2, -self.TOP, 2, 32).contains(QPointF(pos))), None)

    def mouseMoveEvent(self, event):
        self.over = self._at(event.position())
        self.setToolTip(tr("step." + self.steps[self.over].name) if self.over is not None else "")
        self.update()

    def leaveEvent(self, _):
        self.over = None
        self.update()

    def mouseReleaseEvent(self, event):
        i = self._at(event.position())
        if i is not None:
            self.chosen.emit(i)

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "panel")
        boxes, most = self._boxes(), max([step.ms for step in self.steps] + [1.0])
        for i, box in enumerate(boxes):
            if i >= len(self.steps):                                   # not computed (yet)
                dashes(p, box, "ink3", 1.2)
                continue
            step, here = self.steps[i], i == self.value
            image = step.views[0].shown
            k = max(box.width() / image.width(), box.height() / image.height())
            w, h = box.width() / k, box.height() / k
            p.save()
            p.setClipPath(theme.rounded(box, 6))
            p.drawImage(box, image, QRectF((image.width() - w) / 2, (image.height() - h) / 2, w, h))
            if not here and i != self.over:
                p.fillRect(box, theme.color("panel", .42))
            p.restore()
            if here or step.status == "fail":
                theme.frame(p, box.adjusted(-3, -3, 3, 3), "bad" if step.status == "fail" else "hue", 3.5, 8)
            under = box.bottom() + 8
            theme.block(p, QRectF(box.x(), under, box.width(), 4), "over", 2)
            length = max(4.0, box.width() * step.ms / most)
            theme.block(p, QRectF(box.right() - length if right_to_left(self) else box.x(), under, length, 4),
                        "hue" if here else "ink3", 2)
            width = theme.advance(f"{step.ms:.0f}", 13, face=FIGURES) + 2 + theme.advance("ms", 8, face=FIGURES)
            theme.numbers(p, box.right() - width if right_to_left(self) else box.x(), QRectF(0, under + 3, 0, 20),
                          f"{step.ms:.0f}", "ms", 13, "ink" if here else "ink2", "ink3")
        first = 0                                                      # the name of a task over its steps
        for i in range(1, len(self.steps) + 1):
            if i < len(self.steps) and self.steps[i].task == self.steps[first].task:
                continue
            area = boxes[first].united(boxes[i - 1])
            task, here = self.steps[first].task, first <= self.value < i
            text = tr("task." + task)
            if theme.advance(text, 13, 600) > area.width():
                text = task
            theme.write(p, QRectF(area.x(), 8, area.width(), 20), text, 13, "accent" if here else "ink3", 600 if here else 500)
            first = i


class StepHead(Painted, QWidget):
    """The number of the step, and the time it took."""

    def __init__(self):
        super().__init__()
        self.now, self.all, self.ms = 0, 0, 0.0
        self.setFixedHeight(56)

    def set_step(self, now, all_, ms):
        self.now, self.all, self.ms = now, all_, ms
        self.update()

    def paint(self, p):
        theme.part_of(p, QRectF(self.rect()), self.now, self.all, 48, "ink", "ink3")
        text = f"{self.ms:.1f}" if self.ms < 100 else f"{self.ms:.0f}"
        width = theme.advance(text, 20, face=FIGURES) + 4 + theme.advance("ms", 12, face=FIGURES)
        x = 0 if right_to_left(self) else self.width() - width - 1
        theme.numbers(p, x, QRectF(0, .35 * (48 - 20), 0, 56), text, "ms", 20, "ink", "ink3")


class Place(Painted, QWidget):
    """Where a step stands in the code, and in which lecture it was taught: one line, always at the same spot."""

    def __init__(self):
        super().__init__()
        self.code = self.lecture = ""
        self.setFixedHeight(30)

    def set_place(self, code, lecture):
        self.code, self.lecture = code, lecture
        self.update()

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "cell", 8)
        theme.write(p, span(self, 10, self.width() - 20), f"\u200e{self.code}\u200e", 13, "ink", 500)
        if self.lecture:
            number, name = theme.advance(self.lecture, 13, 500), tr("lab.lecture")
            theme.write(p, span(self, self.width() - 10 - number, number), f"\u200e{self.lecture}\u200e", 13, "ink", 500)
            words = theme.advance(name, 13, 500)
            theme.write(p, span(self, self.width() - 16 - number - words, words), name, 13, "ink2", 500)


class CellCard(Painted, QWidget):
    """One letter under the magnifying glass."""

    def __init__(self):
        super().__init__()
        self.cell = None
        self.setMinimumHeight(214)

    def show_cell(self, cell, arabic):
        self.cell, self.arabic = cell, arabic
        self.setVisible(cell is not None)
        self.update()

    def paint(self, p):
        if self.cell is None:
            return
        cell, w = self.cell, self.width()
        theme.write(p, QRectF(0, 0, w, 24), tr("lab.cell", row=cell["row"], col=cell["col"]), 15, "ink", 700)
        size = 80
        for i, (image, name) in enumerate(((cell["picture"], "cell_seen"),
                                           (cell["parts"], "cell_parts" if self.arabic else "cell_template"))):
            box = span(self, i * (size + 6), size, 32, size)
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)               # the pixels should be seen
            p.drawImage(box, to_image(image))
            theme.write(p, box.adjusted(-3, size + 2, 3, 22), tr("lab." + name), 12, "ink2", 500, align=Qt.AlignHCenter)
        # the neighbours, with the letter itself in the middle; the sheet is never turned around
        block, small = span(self, 2 * (size + 6) + 10, size, 32, size), (size - 6) / 3
        for r in range(3):
            for c in range(3):
                box = QRectF(block.x() + c * (small + 3), 32 + r * (small + 3), small, small)
                middle = r == c == 1
                theme.block(p, box, "hue" if middle else "cell", 5)
                theme.write(p, box, cell["around"][r][c], 15, theme.BLACK if middle else "ink", 700 if middle else 500,
                            align=Qt.AlignHCenter)
        theme.write(p, block.adjusted(-8, size + 2, 8, 22), tr("lab.neighbours"), 12, "ink2", 500, align=Qt.AlignHCenter)
        # the three best letters; the lead over the second is what counts
        for i, (letter, score) in enumerate(cell["best"]):
            y = 144 + i * 24
            theme.write(p, span(self, 0, 22, y, 22), letter, 17, "ink", 700 if i == 0 else 500, align=Qt.AlignHCenter)
            full = w - 32 - 58
            theme.block(p, span(self, 32, full, y + 7, 9), "cell", 4)
            theme.block(p, span(self, 32, full * min(1.0, max(0.02, score)), y + 7, 9), "accent" if i == 0 else "ink3", 4)
            theme.write(p, span(self, w - 50, 50, y, 22), f"{score:.3f}", 14, "ink" if i == 0 else "ink2", face=FIGURES,
                        align=Qt.AlignRight)


class FramePicker(QDialog):
    """Choose one frame of a video."""

    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowTitle(tr("lab.video"))
        self.setStyleSheet(f"QDialog {{ background: {theme.color('desk').name()}; }}")
        self.resize(900, 620)
        self.media, self.frame = Media(path), None
        self.stage, self.time, self.where = Stage(), Timeline(), Digits(160)
        self.time.moved.connect(self.show_frame)
        back = Button("", "step-back", "bar", on=lambda: self.show_frame(self.time.position - 1), height=44)
        forward = Button("", "step-forward", "bar", on=lambda: self.show_frame(self.time.position + 1), height=44)
        player = bar(back, forward, self.time, self.where)
        player.setLayoutDirection(Qt.LeftToRight)
        player.layout().setStretch(2, 1)
        answers = row(None, Button(tr("words.cancel"), kind="desk", on=self.reject, height=44),
                      Button(tr("solve.inspect"), "lab", "lab", on=self.accept, height=44))
        self.setLayout(column(self.stage, player, 6, answers, margins=(EDGE, EDGE, EDGE, EDGE)))
        self.layout().setStretch(0, 1)
        self.show_frame(self.media.length // 4)

    def show_frame(self, position):
        position = max(0, min(self.media.length - 1, position))
        self.media.seek(position)
        frame = self.media.read()
        if frame is not None:
            self.frame = frame
            self.stage.set_image(to_image(frame))
        self.time.set_position(position, self.media.length)
        self.where.set_text(str(position + 1), f"/{self.media.length}")

    def done(self, result):
        self.media.close()
        super().done(result)


class LabPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_, self.session = window, window.session
        self.pipeline = self.worker = self.cell = self.source = None
        self.steps, self.index, self.view, self.old = [], 0, 0, []
        self.stage = Stage(zooms=True)
        self.stage.layers = [self.paint_notes, self.paint_cell]
        self.stage.clicked.connect(self.click)
        self.stage.resized.connect(lambda *_: self.show_view())

        menu = drop_menu(self, "lab")

        def now():
            window.pages["solve"].examine()
        for name, function in (("lab.picture", self.choose_picture), ("lab.video", self.choose_frame), ("lab.now", now)):
            menu.addAction(tr(name), function)
        menu.addAction(tr("solve.examples")).setEnabled(False)
        for example in examples.available():
            if example.note in ("picture_note", "trial_note"):
                menu.addAction(tr("example." + example.name), lambda e=example: self.open_example(e))
        self.name = SourceButton(menu, "desk", 36)
        self.name.setFixedWidth(360)
        self.save = Button(tr("lab.export"), "download", "desk", on=self.export, height=36)
        self.tools, self.fixed = plain(row(None, self.name, self.save)), [self.name]

        self.views = plain(row())
        self.compare = Switch(tr("lab.compare"), lambda _: self.show_view(), True, height=40)
        self.compare.setFixedWidth(self.compare.sizeHint().width())
        self.keys = bar(self.views, None, self.compare,
                        Button("", "zoom-out", "bar", on=lambda: self.stage.zoom_by(.8), height=KEYS),
                        Button("", "zoom-in", "bar", on=lambda: self.stage.zoom_by(1.25), height=KEYS),
                        Button("", "full", "bar", tr("lab.fit"), self.stage.whole, KEYS))

        self.head, self.title, self.text = StepHead(), label("", "title", wrap=True), label("", "text", wrap=True)
        self.where = Place()
        self.facts, self.place, self.hint = Facts(), Facts(), label("", "small", wrap=True)
        self.inspector = CellCard()
        rtl = right_to_left(self)
        end = (12, 0, 0, 0) if rtl else (0, 0, 12, 0)                  # between the text and the scroll bar
        body = plain(column(self.title, self.text, 4, self.facts, 2, self.hint, self.inspector, self.place, None, gap=6,
                            margins=end))
        self.back = Button("", "next" if rtl else "back", "main", tr("lab.previous"), lambda: self.go(-1), KEYS)
        self.next = Button(tr("lab.next"), kind="main", on=lambda: self.go(1), height=KEYS, wide=True)
        self.run = Button("", "play", "main", tr("lab.run"), self.show_all, KEYS, toggles=True)
        sheet = card(column(plain(column(self.head, margins=end)), scrolling(body), plain(column(self.where, margins=end)),
                            gap=4, margins=(4, 8, 16, 14) if rtl else (16, 8, 4, 14)))
        self.side = plain(column(sheet, row(self.back, self.next, self.run)), SIDE)
        self.side.layout().setStretch(0, 1)

        self.strip = Strip()
        self.strip.chosen.connect(self.show_step)
        upper = row(column(self.stage, self.keys), self.side)
        self.work = plain(column(upper, self.strip, margins=(EDGE, 0, EDGE, EDGE)))
        self.opening = Opening("lab", [("lab.picture", "image", self.choose_picture), ("lab.video", "film", self.choose_frame),
                                       ("lab.now", "shutter", now)], window, self.open_example)
        self.stack = QStackedLayout(self)
        for widget in (self.opening, self.work):
            self.stack.addWidget(widget)
        self.timer = QTimer(self, interval=2600)
        self.timer.timeout.connect(lambda: self.go(1))
        self.session.words_changed.connect(self.words_changed)
        self.empty()

    def empty(self):
        self.stack.setCurrentWidget(self.opening)
        self.name.hide()
        self.save.hide()

    # ---------- which picture ----------
    def choose_picture(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("solve.open_picture"), "", file_filter("solve.pictures", PICTURES))
        if path:
            self.open_picture(path)

    def open_picture(self, path):
        frame = read_picture(path)
        if frame is None:
            self.window_.toast(tr("msg.open_failed"), "warn")
            return
        beside = self.session.words_beside(path)
        if beside and self.session.load_words(beside):
            self.window_.toast(tr("msg.words_found", name=os.path.basename(beside)), "text")
        self.inspect(dict(frame=frame, name=os.path.basename(path), live=None))

    def choose_frame(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("solve.open_video"), "", file_filter("solve.videos", VIDEOS))
        if not path:
            return
        try:
            picker = FramePicker(self, path)
        except IOError:
            self.window_.toast(tr("msg.open_failed"), "warn")
            return
        if picker.exec() and picker.frame is not None:
            self.inspect(dict(frame=picker.frame, live=None,
                              name=f"{os.path.basename(path)} · {picker.time.position + 1}"))

    def open_example(self, example):
        media = Media(example.path)
        if media.kind == "trial":
            media.position = 105
        frame = media.read()
        media.close()
        self.source = None                                   # the new word list is not for the old picture
        self.session.load_words(example.words_path, example.free_path)
        self.inspect(dict(frame=frame, name=tr("example." + example.name), live=None))

    def inspect(self, source):
        """Run the pipeline on dict(frame, name, live)."""
        self.stop_worker()
        self.source, self.steps, self.index, self.view, self.cell = source, [], 0, 0, None
        self.run.setChecked(False)
        self.stack.setCurrentWidget(self.work)
        self.name.set_source("shutter" if source["live"] else "image", source["name"])
        self.name.show()
        self.save.show()
        self.save.setEnabled(False)
        self.pipeline = Pipeline(source["frame"], self.session.words, self.session.free_path, source["live"])
        self.worker = Worker(self.pipeline)
        self.worker.step.connect(self.add_step)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def words_changed(self):
        """Other words: the same picture again."""
        if self.source is not None and self.isVisible() and self.session.words:
            self.inspect(self.source)

    def stop_worker(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stopping = True
            self.worker.step.disconnect()
            self.worker.finished.disconnect()
            self.old = [w for w in self.old if w.isRunning()] + [self.worker]      # it ends by itself

    def add_step(self, pipeline, step):
        if pipeline is not self.pipeline:
            return
        self.steps.append(step)
        bent = any(s.name == "mesh" for s in self.steps)
        self.strip.set_steps(self.steps, 15 + bent + bool(self.source["live"]))
        if len(self.steps) == 1:
            self.show_step(0)
        self.show_number()

    def finished(self):
        if self.steps:
            self.strip.set_steps(self.steps, len(self.steps))
            self.save.setEnabled(True)
            self.show_number()
            if self.steps[-1].status == "fail":              # no grid: show the place where it ends
                self.show_step(len(self.steps) - 1)

    # ---------- showing a step ----------
    def show_number(self):
        self.head.set_step(self.index + 1, self.strip.expected, self.steps[self.index].ms)
        self.back.setEnabled(self.index > 0)
        self.next.setEnabled(self.index + 1 < len(self.steps))

    def show_step(self, index):
        index = max(0, min(len(self.steps) - 1, index))
        step = self.steps[index]
        self.stage.soften()
        self.index, self.view = index, 0
        self.strip.set_value(index)
        self.show_number()
        self.title.setText(tr("step." + step.name))
        text = tr("step." + step.name + ".text")
        if step.status == "fail":
            text = tr("lab.stopped") + "\n\n" + text
        self.text.setText(text)
        self.facts.set_facts([(tr("fact." + name), str(value)) for name, value in step.facts])
        self.where.set_place(step.code, step.lecture)
        layout = self.views.layout()
        clear(layout)
        names = [(str(i), v.name if v.name.startswith("#") else tr("view." + v.name), "") for i, v in enumerate(step.views)]
        chooser = Segments(names, "0", 40, lambda i: self.show_view(int(i)), "panel")
        chooser.setVisible(len(names) > 1)
        layout.addWidget(chooser)
        self.show_view(0, keep=False)

    def show_view(self, index=None, keep=True):
        if not self.steps:
            return
        if index is not None:
            keep = keep and self.view_now().image.shape == self.steps[self.index].views[index].image.shape
            self.view = index
        view = self.view_now()
        self.compare.setVisible(view.before is not None)
        both = view.before is not None and self.compare.isChecked()
        # two pictures beside each other; only the last step has the line that one can move
        self.stage.twin = both and view.name != "result" and self.stage.side_by_side(view.shown_before, view.shown)
        self.stage.set_image(view.shown, 1.0, view.shown_before if both else None, keep)
        self.show_cell()

    def view_now(self):
        return self.steps[self.index].views[self.view]

    def go(self, count):
        if self.steps:
            if self.index + count >= len(self.steps):
                self.run.setChecked(False)
                return
            self.show_step(self.index + count)

    def step(self, count):
        """The arrow keys: the film runs from right to left in Arabic."""
        self.go(-count if right_to_left(self) else count)

    def show_all(self, on):
        """Play the steps like a film."""
        self.run.set_icon("pause" if on else "play")
        if on:
            if self.index + 1 >= len(self.steps):
                self.show_step(0)
            self.timer.start()
        else:
            self.timer.stop()

    def toggle(self):
        self.run.toggle()

    # ---------- one cell ----------
    def click(self, x, y):
        cell = self.pipeline.cell_at(self.view_now(), x, y)
        self.cell = None if cell == self.cell else cell
        self.show_cell()

    def show_cell(self):
        view, ready = self.view_now(), self.pipeline.cells is not None
        usable = ready and bool(view.space)
        self.hint.setText(tr("lab.cell_hint"))
        self.hint.setVisible(usable and self.cell is None)
        data = self.pipeline.inspect(*self.cell) if usable and self.cell else None
        self.inspector.show_cell(data, self.pipeline.arabic)
        for widget in (self.text, self.facts):                 # else the letter would be below the fold
            widget.setVisible(data is None)
        self.place.setVisible(data is not None)
        if data:
            facts = [(tr("lab.cell_place"), f"\u200e({data['place'][0]:.1f}, {data['place'][1]:.1f})")]
            if data["words"]:
                facts.append((tr("lab.cell_words"), " ، ".join(data["words"]) if self.pipeline.arabic
                              else ", ".join(data["words"])))
            self.place.set_facts(facts)
        self.stage.update()

    def paint_notes(self, p, stage):
        """The numbers of this picture, in the same size however large it is shown."""
        if self.steps:
            notes.paint(p, self.view_now().notes, stage.place)

    def paint_cell(self, p, stage):
        """A frame around the chosen cell, and a thin one around each neighbour."""
        if not self.cell or not self.steps or not self.view_now().space or self.pipeline.cells is None:
            return
        view, (r, c) = self.view_now(), self.cell
        rows, cols = len(self.pipeline.cells), len(self.pipeline.cells[0])
        p.setBrush(Qt.NoBrush)
        for dr, dc in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b] + [(0, 0)]:
            if 0 <= r + dr < rows and 0 <= c + dc < cols:
                shape = QPolygonF([stage.place(x, y) for x, y in self.pipeline.place_in(view, r + dr, c + dc)])
                p.setPen(QPen(theme.color(theme.BLACK if dr or dc else "hue"), 1.6 if dr or dc else 5))
                p.drawPolygon(shape)

    # ---------- saving ----------
    def export(self):
        folder = QFileDialog.getExistingDirectory(self, tr("lab.export"))
        if folder:
            try:
                page = save_report(self.pipeline, self.steps, self.source["name"], folder)
            except OSError:
                self.window_.toast(tr("msg.save_failed"), "warn")
                return
            self.window_.toast(tr("lab.exported", path=shown_path(os.path.dirname(page))), "good")

    def leave(self):
        self.run.setChecked(False)

    def close_page(self):
        self.stop_worker()
        for worker in self.old:
            worker.wait(CLOSING)
