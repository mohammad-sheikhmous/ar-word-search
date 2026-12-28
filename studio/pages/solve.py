"""Solve: a camera, a video or pictures, with the ink on the paper and the word list beside it.

Nothing covers a sheet that has been found: what the machine says stands in the header, and the
measurements have a line of their own under the picture."""
import os
import time

import numpy as np
from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer
from PySide6.QtGui import QPainter, QPolygonF
from PySide6.QtWidgets import QFileDialog, QGridLayout, QStackedLayout, QWidget

from ar_wordsearch import arabic
from ar_wordsearch.overlay import palette

from .. import examples, theme
from ..media import PICTURES, VIDEOS, kind_of
from ..opening import Opening
from ..stage import Stage
from ..texts import tr
from ..theme import EDGE, FIGURES
from ..widgets import (Button, Digits, Painted, Rule, Say, SourceButton, StateTrack, Switch, Timeline, Word, bar, card, column,
                       drop_menu, plain, right_to_left, row, slide, span)
from ..words_panel import WordsPanel

SPEEDS = (.25, .5, 1.0, 2.0)
SIDE, KEY = 320, 44                          # px: width of the paper beside the stage, height of a key
SCAN, TAIL = 520, 26                         # ms for the light to run over all letters; letters that still shine
PATIENCE = 300                               # ms: only a source that takes longer to open gets a message
ICONS = dict(camera="camera", video="video", picture="image", folder="folder", trial="film")


def clock(frames, rate):
    seconds = int(frames / max(rate, 1))
    return f"{seconds // 60}:{seconds % 60:02d}"


def word_marks(words, hits, choices=None, drawn=None):
    """The word list for one Shot, in the inks of the lines. drawn: {word: how much of its line, 0..1}."""
    out = []
    for word, color in zip(words, palette(len(words), ink=True)):
        found = hits.get(word)
        note = (choices or {}).get(word) or (f"×{len(found)}" if found and len(found) > 1 else "")
        out.append(Word(word, theme.bgr(color), "missing" if not found else "doubt" if found[0][1] else "found",
                        "?" if found and found[0][1] and not note else note, None if drawn is None else drawn.get(word, 0.0)))
    return out


def file_filter(name, endings):
    return f"{tr(name)} ({' '.join('*' + e for e in endings)})"


def tone_of(page):
    """The colour of a page as OpenCV needs it, for the four corners around the grid."""
    c = theme.page_hue(page)
    return c.blue(), c.green(), c.red()


class Readout(Painted, QWidget):
    """The measurements of the last picture, in one line."""

    def __init__(self):
        super().__init__()
        self.cells, self.count = [], 8
        self.setFixedHeight(58)

    def show_cells(self, cells, count):
        """cells: [(name, value, unit)]; count: how many there can be, so none moves when some are missing."""
        if (cells, count) != (self.cells, self.count):
            self.cells, self.count = cells, count
            self.update()

    def paint(self, p):
        theme.block(p, QRectF(self.rect()), "panel")
        width, rtl = (self.width() - 12) / self.count, right_to_left(self)
        for i in range(self.count):
            box = span(self, 6 + i * width, width)
            if i:
                p.fillRect(span(self, 6 + i * width, 1, 14, 30), theme.color("over"))
            if i < len(self.cells):
                name, value, unit = self.cells[i]
                theme.write(p, box.adjusted(12, 8, -12, -32), tr("num." + name), 12, "ink2", 400)
                length = theme.advance(value, 19, face=FIGURES) + (theme.advance(unit, 12, face=FIGURES) + 3.5 if unit else 0)
                x = box.right() - 12 - length if rtl else box.x() + 12         # a number too begins where a line starts
                theme.numbers(p, x, box.adjusted(0, 26, 0, -7), value, unit, 19, "ink", "ink3")


class SolvePage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_, self.session, self.engine = window, window.session, window.session.engine
        self.kind, self.path, self.name, self.shot, self.length = None, "", "", None, 0
        self.ticket, self.kept, self.quick = 0, None, False      # number of our source; what leave() keeps for enter()
        self.said, self.loud, self.since = ("", ""), False, 0.0  # see tell(); when the present state began
        self.nears = {True: True, False: False}                  # show the grid large? {a picture?: yes or no}
        self.stage, self.full_screen = Stage(), False
        self.stage.layers = [self.paint_points, self.paint_scan, self.paint_message]
        self.stage.resized.connect(lambda w, h: self.isVisible() and self.engine.set_room(w, h))
        self.states, self.say, self.readout = StateTrack(), Say(), Readout()
        self.tools, self.fixed = plain(row(None, self.say, 10, self.states)), [self.states]
        self.slow = QTimer(self, singleShot=True, interval=PATIENCE)
        self.slow.timeout.connect(lambda: self.stage.clear("wait", tr("solve.opening")))

        self.words = WordsPanel(self.session, window.toast, self.focus_word)
        self.words.setMinimumHeight(190)
        self.free = Switch(tr("solve.free"), lambda on: self.session.set_words(
            self.session.words, self.session.words_path, on), self.session.free_path, tr("solve.free_tip"))
        self.letters = Switch(tr("solve.letters"), lambda _: self.equip(), tip=tr("solve.letters_tip"))
        self.points = Switch(tr("solve.points"), lambda _: self.stage.update())
        self.numbers = Switch(tr("solve.numbers"), lambda _: self.equip())
        self.details = Switch(tr("solve.details"), self.readout.setVisible)
        self.readout.hide()
        self.next_path = Button(tr("solve.next_path"), "route", "plain", tr("solve.next_path_tip"), self.engine.next_path,
                                32, size=14)
        self.inspect = Button(tr("solve.inspect"), "lab", "lab", on=self.examine, height=48, wide=True, size=15)
        self.play_it = Button(tr("solve.game"), "game", "play", on=lambda: window.play_current(), height=48, wide=True, size=15)
        cells = QGridLayout()
        cells.setContentsMargins(6, 6, 6, 6)
        cells.setSpacing(2)
        for i, switch in enumerate((self.letters, self.numbers, self.details, self.points)):
            cells.addWidget(switch, i // 2, i % 2)
        last = row(self.free, self.next_path, gap=2)
        last.setStretch(0, 1)
        cells.addLayout(last, 2, 0, 1, 2)
        self.side = plain(column(card(column(self.words, margins=(16, 12, 16, 12))), card(cells), self.inspect, self.play_it),
                          SIDE)
        self.side.layout().setStretch(0, 1)

        self.build_transport()
        self.work = plain(row(column(self.stage, self.readout, self.bar), self.side, margins=(EDGE, 0, EDGE, EDGE)))
        self.opening = Opening("solve", [(f"solve.{kind}", ICONS[kind], lambda kind=kind: self.choose(kind))
                                         for kind in ("camera", "video", "picture", "folder")], window, self.open_example)
        self.views = QStackedLayout(self)
        for widget in (self.opening, self.work):
            self.views.addWidget(widget)
        self.session.words_changed.connect(self.forget)
        self.engine.opened.connect(self.opened)
        self.close_source()

    def build_transport(self):
        """The keys under the stage."""
        engine = self.engine

        def key(icon, tip="", on=None, **more):
            return Button("", icon, "bar", tip, on, KEY, **more)
        self.source = SourceButton(self.source_menu())
        self.playing = key("pause", tr("key.space"), self.toggle)
        self.back, self.forward = key("step-back", on=lambda: engine.step(-1)), key("step-forward", on=lambda: engine.step(1))
        self.time = Timeline()
        self.time.moved.connect(engine.seek)
        self.clock = Digits(104)
        self.speed = Button("\u200e1×", kind="bar", height=KEY)
        menu = drop_menu(self.speed, "solve")
        for value in SPEEDS:
            menu.addAction(f"\u200e{value:g}×", lambda value=value: self.set_speed(value))
        self.speed.setMenu(menu)
        self.repeat = key("repeat", tr("solve.loop"), lambda on: engine.set("loop", on), toggles=True)
        self.camera = key("camera", tr("solve.next_camera"), self.next_camera)
        self.mirror = key("mirror", tr("solve.mirror"), self.set_mirror, toggles=True)
        self.mirror.setChecked(self.session.settings["mirror"])
        self.near = key("zoom-in", tr("solve.near"), self.set_near, toggles=True)
        self.again = key("restart", tr("solve.again"), self.restart)
        self.snap = key("shutter", tr("solve.snapshot"), self.snapshot)
        self.full = key("full", tr("solve.full"), lambda: self.window_.toggle_full())
        # the player itself always runs from left to right, like every video player
        self.player = plain(row(self.back, self.playing, self.forward, self.time, self.clock, self.speed, self.repeat, gap=2))
        self.player.setLayoutDirection(Qt.LeftToRight)
        self.player.layout().setStretch(3, 1)
        self.bar = bar(self.source, Rule(), self.player, self.camera, self.mirror, self.near, self.again, self.snap, self.full)

    def source_menu(self):
        menu, last = drop_menu(self, "solve"), None
        for kind in ("camera", "video", "picture", "folder"):
            menu.addAction(tr("solve." + kind), lambda kind=kind: self.choose(kind))
        for example in examples.available():
            if example.note != last:
                menu.addAction(tr("solve.examples") + ": " + tr("example." + example.note)).setEnabled(False)
            last = example.note
            menu.addAction(tr("example." + example.name), lambda e=example: self.open_example(e))
        return menu

    # ---------- opening ----------
    def choose(self, kind):
        folder = os.path.dirname(self.path) if self.kind != "camera" else ""
        if kind == "camera":
            path = str(self.session.settings["camera"])
        elif kind == "folder":
            path = QFileDialog.getExistingDirectory(self, tr("solve.open_folder"), folder)
        else:
            title, name, endings = (("solve.open_video", "solve.videos", VIDEOS) if kind == "video" else
                                    ("solve.open_picture", "solve.pictures", PICTURES))
            path, _ = QFileDialog.getOpenFileName(self, tr(title), folder, file_filter(name, endings))
        if path:
            self.open(path)

    def open_example(self, example):
        with self.engine.together():                             # else the old picture is solved with the new words
            self.session.load_words(example.words_path, example.free_path)
            self.open(example.path, example.position, beside=False, name=tr("example." + example.name))

    def open(self, path, position=0, beside=True, play=True, quick=False, name=""):
        """beside: look for a word list that lies next to the file. quick: this source was here before,
        so its picture and its result stay until the new ones are there. name: a better one than the
        name of the file."""
        self.path, self.name, self.kind, self.quick = path, name, None, quick
        self.show_keys(kind_of(path))
        self.views.setCurrentWidget(self.work)
        if not quick:
            self.forget()
            self.slow.start()
        still = kind_of(path) == "pictures"
        with self.engine.together():
            found = self.session.words_beside(path) if beside and not path.isdigit() else None
            if found and self.session.load_words(found):
                self.window_.toast(tr("msg.words_found", name=os.path.basename(found)), "text")
            self.engine.claim(None)
            self.engine.focus(self.chosen)
            self.near.setChecked(self.nears[still])
            self.equip()
            self.ticket = self.engine.open(path, position, play, quick)

    def equip(self):
        """The engine works for the game too: tell it how this page wants its picture."""
        self.engine.set("near", self.near.isChecked())
        self.engine.set("tone", tone_of("solve"))
        self.engine.set("show_letters", self.letters.isChecked())
        self.engine.set("show_numbers", self.numbers.isChecked())

    def opened(self, info):
        """The engine has opened a source."""
        if info["ticket"] != self.ticket:
            return                                                # it is for the game
        if info["kind"] is None:
            self.close_source()
            return
        self.kind, self.length = info["kind"], info["length"]
        if not self.quick:
            self.shot = None
        shot = self.engine.take()
        if shot is not None:
            self.show_shot(shot)                                  # it can be faster than this message

    def show_keys(self, kind):
        """The keys and the name for this kind of source."""
        folder = kind == "pictures" and os.path.isdir(self.path)
        many, moving = kind == "video" or folder, kind in ("video", "trial")
        self.source.set_source(ICONS["folder" if folder else "picture" if kind == "pictures" else kind], self.name or (
            tr("solve.camera_n", n=self.path) if kind == "camera" else os.path.basename(os.path.normpath(self.path))))
        self.player.setVisible(many or moving)
        self.playing.setVisible(moving)
        for widget in (self.time, self.clock, self.back, self.forward):
            widget.setVisible(many)
        self.speed.setVisible(kind == "video")
        self.repeat.setVisible(kind == "video")
        self.source.setMaximumWidth(250 if many else 9999)        # the time line gets the room
        self.bar.layout().setStretch(0, 0 if many else 1)
        self.bar.layout().setStretch(2, int(many))
        self.camera.setVisible(kind == "camera")
        self.mirror.setVisible(kind == "camera")
        self.points.setEnabled(kind != "pictures")
        self.states.setVisible(kind != "pictures")                # nothing is tracked on a picture

    def close_source(self):
        self.kind, self.path, self.name, self.shot = None, "", "", None
        self.slow.stop()
        self.stage.clear()
        self.states.set_state("")
        self.states.hide()
        self.say.say()
        for key in (self.next_path, self.player, self.camera, self.mirror):      # until show_keys()
            key.hide()
        self.forget()
        self.views.setCurrentWidget(self.opening)

    # ---------- controls ----------
    def toggle(self):
        if self.shot:
            self.engine.play(not self.shot.playing)

    def step(self, count):
        if self.shot and self.shot.length > 1:
            self.engine.step(count)

    def set_speed(self, value):
        self.speed.setText(f"\u200e{value:g}×")
        self.engine.set("speed", value)

    def set_mirror(self, on):
        self.session.settings["mirror"] = on
        self.engine.set("mirror", on)

    def set_near(self, on):
        """The grid as large as the stage. Remembered for pictures and for moving sources."""
        self.nears[kind_of(self.path) == "pictures"] = on
        self.engine.set("near", on)

    def next_camera(self):
        self.session.settings["camera"] = (int(self.path) + 1) % 4
        self.open(str(self.session.settings["camera"]))

    def snapshot(self):
        if self.shot:
            self.stage.flash()
            self.engine.snapshot()

    def examine(self):
        """This moment in the lab, with the name that it has here."""
        many = self.kind == "pictures" and self.length > 1        # there every picture has its own name
        self.engine.freeze("" if self.kind is None or many else self.source.text())

    def restart(self):
        self.forget()
        self.engine.focus(None)
        self.engine.reset()

    def focus_word(self, word):
        """Show only the line of this word; a second click shows all again."""
        if self.hits.get(word):
            self.chosen = None if self.chosen == word else word
            self.engine.focus(self.chosen)
            self.refresh_words()

    def forget(self):
        """Nothing is found yet."""
        self.hits, self.done, self.chosen, self.known = {}, set(), None, None
        self.scan, self.scanned = 1.0, False
        self.free.show_state(self.session.free_path)
        self.words.show_words([Word(w) for w in self.session.words], 0)

    # ---------- what the engine sends ----------
    def show_shot(self, shot):
        if self.kind is None or shot.ticket != self.ticket:
            return
        before, self.shot = self.shot, shot
        if before is None or shot.kind == "pictures" and (shot.position, shot.ticket) != (before.position, before.ticket):
            self.slow.stop()
            self.stage.soften()
        if before is None or shot.state != before.state:
            self.since = time.perf_counter()
        self.stage.set_image(shot.image, shot.unit, origin=shot.origin)
        self.states.set_state(shot.state)
        self.follow(shot)
        self.tell()
        self.next_path.setVisible(bool(shot.choices))
        self.playing.set_icon("pause" if shot.playing else "play")
        self.time.set_position(shot.position, shot.length)
        if shot.length:
            now, all_ = ((str(shot.position + 1), str(shot.length)) if self.kind == "pictures" else
                         (clock(shot.position, shot.rate), clock(shot.length, shot.rate)))
            self.clock.set_text(now, "/" + all_)
        if self.details.isChecked():
            self.readout.show_cells(self.cells(), 5 if self.kind == "pictures" else 8)

    def follow(self, shot):
        """The word list goes along with the lines on the sheet."""
        if shot.state == "TRACK":
            known = shot.hits, shot.drawn, shot.choices
            if known != self.known:
                self.known, self.hits = known, shot.hits
                self.done = {w for w, found in shot.hits.items() if found and (w in self.done or shot.drawn.get(w, 0) >= 1)}
                self.refresh_words()
        elif shot.state == "READ" and shot.spots is not None:
            if not self.scanned:
                self.scanned = True
                slide(self, self._scan, 0.0, 1.0, SCAN, QEasingCurve.Linear)
        else:
            self.scanned = False

    def _scan(self, value):
        self.scan = value
        self.stage.update()

    def refresh_words(self):
        drawn = {**(self.shot.drawn if self.shot else {}), **dict.fromkeys(self.done, 1.0)}
        words = word_marks(self.session.words, self.hits, self.shot.choices if self.shot else None, drawn)
        self.words.show_words(words, len(self.done), self.chosen)

    def cells(self):
        """The measurements of the last picture: [(name, value, unit)]."""
        shot, n = self.shot, self.shot.numbers
        cells = [("speed", f"{shot.fps:.0f}", "fps")] if self.kind != "pictures" else []
        cells += [("update", f"{shot.ms['update']:.0f}", "ms"), ("draw", f"{shot.ms['draw']:.0f}", "ms")]
        if n:
            cells += [("grid", f"{n['rows']}×{n['cols']}", ""), ("cell", f"{n['cell']:.0f}", "px"),
                      ("bent" if n["bent"] else "tilt", f"{n['tilt']:.0f}°", "")]
        if n and shot.votes:
            cells += [("error", f"{n['error']:.2f}", "px"), ("votes", f"{shot.votes[0]}/{shot.votes[1]}", "")]
        return cells

    # ---------- what the machine says ----------
    def message(self):
        """(icon, one sentence about what is happening), or None: the last one still holds."""
        shot = self.shot
        if shot.state == "TRACK":
            if not any(shot.hits.values()):
                early = shot.votes is not None and shot.votes[0] < 5
                return ("wait", tr("say.READ")) if early else ("warn", tr("say.no_words"))
            if self.kind != "pictures":
                return "good", tr("say.TRACK")
            if any(part < 1 for part in shot.drawn.values()):
                return None                                       # first the lines, then the result
            found = sum(bool(h) for h in shot.hits.values())
            return "good", tr("say.solved", found=found, all=len(self.session.words), seconds=f"{shot.ms['update'] / 1000:.1f}")
        if self.kind == "pictures" and shot.state == "SEARCH":
            return "warn", tr("say.no_grid")
        return {"SEARCH": "eye", "LOST": "warn"}.get(shot.state, "wait"), tr("say." + shot.state)

    def tell(self):
        """In the header. On the stage only when no sheet lies there that it could cover, or when there is
        no header."""
        said = self.message()
        if said is not None:
            self.said = said
        empty = self.shot.state in ("SEARCH", "LOST") and (self.kind == "pictures" or time.perf_counter() - self.since > .7)
        self.loud = self.full_screen or empty
        self.say.say(*(("", "") if self.loud else self.said))

    def hush(self, on):
        """A message of the window stands in the header: this page is silent for that time."""
        self.say.setVisible(not on)

    # ---------- painted over the picture ----------
    def paint_points(self, p, stage):
        """The points that the tracker follows. Small: the letters under them should stay readable."""
        if self.points.isChecked() and self.shot and self.shot.points is not None:
            for x, y in self.shot.points:
                at = stage.place(x, y)
                theme.block(p, QRectF(at.x() - 3, at.y() - 3, 6, 6), theme.BLACK, 3)
                theme.block(p, QRectF(at.x() - 2, at.y() - 2, 4, 4), theme.HUES["home"], 2)

    def paint_scan(self, p, stage):
        """While the letters are read, a light runs over them, line after line."""
        if self.scan >= 1 or self.shot is None or self.shot.spots is None:
            return
        places = self.shot.spots
        rows, cols = places.shape[:2]
        order = np.arange(rows * cols).reshape(rows, cols)
        if arabic.is_arabic(self.session.words):
            order = order[:, ::-1]
        age = self.scan * (rows * cols + TAIL) - order            # how many letters ago the light was here
        along, down = (.46 * np.gradient(places, axis=axis) for axis in (1, 0))
        corners = np.stack([places - along - down, places + along - down, places + along + down, places - along + down], 2)
        p.setPen(Qt.NoPen)
        p.setCompositionMode(QPainter.CompositionMode_Multiply)
        for (r, c) in np.argwhere((age >= 0) & (age < TAIL)):
            p.setBrush(theme.color(theme.HUES["solve"], 1 - age[r, c] / TAIL))
            p.drawPolygon(QPolygonF([stage.place(x, y) for x, y in corners[r, c]]))

    def paint_message(self, p, stage):
        if self.shot is not None and self.loud:
            width = min(theme.advance(self.said[1], 16, 600) + 44 + 32, stage.width() - 24)
            stage.notice(p, QRectF((stage.width() - width) / 2, stage.height() - 58, width, 44), *self.said)

    # ---------- coming and going ----------
    def enter(self):
        if not self.path:
            return
        words, position, playing, found = self.kept
        with self.engine.together():
            self.engine.set_room(*self.stage.pixels())
            if words != self.session.word_list:                   # the game has used other words
                self.session.set_words(*words)
            self.hits, self.done, self.chosen = found             # the list is there before the picture
            self.refresh_words()
            self.words.count.settle()
            if self.engine.tickets != self.ticket:                # and another source
                live = self.kind in ("camera", "trial")
                self.open(self.path, position, beside=False, play=playing or live, quick=True, name=self.name)
            elif playing:
                self.engine.play(True)

    def hand_over(self, page):
        """The pages are built anew in another language or look: the new one opens the same source."""
        page.path, page.name, page.kept, page.nears = self.path, self.name, self.kept, self.nears

    def leave(self):
        position, playing = (self.shot.position, self.shot.playing) if self.shot else (0, True)
        self.kept = self.session.word_list, position, playing, (self.hits, self.done, self.chosen)
        self.slow.stop()
        self.engine.play(False)

    def set_full(self, on):
        """Only the picture, for showing it to others."""
        self.full_screen = on
        self.side.setVisible(not on)
        self.work.layout().setContentsMargins(*((0, 0, 0, 0) if on else (EDGE, 0, EDGE, EDGE)))
        if self.shot:
            self.tell()
