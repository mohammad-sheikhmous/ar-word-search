"""Play: the player searches with the mouse on the real sheet, also while the paper moves."""
import math
import os
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFileDialog, QStackedLayout, QWidget

from ar_wordsearch import arabic
from ar_wordsearch.overlay import palette

from .. import examples, maker, sheet_print, sounds, texts, theme
from ..engine import MACHINE_COLOR
from ..game import HINT, MACHINE, NOBODY, PLAYER, Game, line_between
from ..media import PICTURES, kind_of, write_picture
from ..opening import Opening
from ..solver import cell_size, nearest_cell
from ..stage import Stage
from ..texts import tr
from ..theme import EDGE, FIGURES
from ..widgets import (Button, Painted, Segments, Word, WordList, card, column, drop_menu, label, plain, right_to_left,
                       row, scrolling, slide, span)
from .solve import SIDE, file_filter, tone_of

ENOUGH = 3                       # readings per letter of a moving sheet before a game can start
GONE = 6                         # tenths of a second without the paper before a live game waits


def time_text(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


class Score(Painted, QWidget):
    """Two large numbers, and one cell for every word: those of the player fill from the side where a
    line starts, those of the machine come from the other side."""

    def __init__(self):
        super().__init__()
        self.game = None
        self.setFixedHeight(128)

    def show_game(self, game):
        self.game = game
        self.update()

    def paint(self, p):
        game, rtl, w = self.game, right_to_left(self), self.width()
        theme.block(p, QRectF(self.rect()), "panel")
        against = game is not None and game.mode == "machine"
        if against:
            values = [(tr("play.you"), str(game.count(PLAYER))), (tr("play.the_machine"), str(game.count(MACHINE)))]
        else:
            values = [(tr("play.score"), str(game.score if game else 0)),
                      (tr("play.clock"), time_text(game.elapsed if game else 0))]
        for i, (name, value) in enumerate(values):
            line = QRectF(16, 0, w - 32, 0)
            at = Qt.AlignAbsolute | (Qt.AlignLeft if rtl == bool(i) else Qt.AlignRight)
            theme.write(p, line.adjusted(0, 12, 0, 32), name, 14, "ink2", 400, align=at)
            theme.write(p, line.adjusted(0, 34, 0, 88), value, 42, "ink", face=FIGURES, align=at)
        if game is None:
            return
        if game.streak > 1 and not game.over:
            text = tr("play.streak", n=game.streak)
            width = theme.advance(text, 13, 500) + 24
            theme.stroke(p, QRectF((w - width) / 2, 10, width, 24), "hue")
            theme.write(p, QRectF(0, 10, w, 24), text, 13, theme.BLACK, 500, align=Qt.AlignHCenter)
        count, mine, its = len(game.words), game.count(PLAYER), game.count(MACHINE)
        width = (w - 32 - 4 * (count - 1)) / count
        for i in range(count):
            box = span(self, 16 + i * (width + 4), width, 100, 13)
            theme.block(p, box, "hue" if i < mine else "ink" if i >= count - its else "over", 4)
            if against and not game.over and i == count - its - 1:             # the machine's next word is on its way
                part = width * game.machine_progress()
                theme.block(p, QRectF(box.left() if rtl else box.right() - part, box.y(), part, box.height()), "ink3", 4)


def star(middle, size):
    """Two squares over each other, as in old Arabic ornaments."""
    points = []
    for k in range(16):
        angle, radius = k * math.pi / 8, size * (1 if k % 2 == 0 else .765)
        points.append(middle + QPointF(math.sin(angle), -math.cos(angle)) * radius)
    return QPolygonF(points)


class Sign(Painted, QWidget):
    """A dark card over the sheet: "ready", "paused" and the result."""
    WIDE, SIZE = 620, 52                     # px: its width, more when there are facts; the title

    def __init__(self, stage):
        super().__init__(stage)
        self.title = self.text = self.extra = ""
        self.facts, self.stars, self.grown, self.functions, self.top = [], None, 0.0, [], 0
        self.buttons = [Button("…", "play", kind, height=48, size=16) for kind in ("play", "band", "band")]
        for i, button in enumerate(self.buttons):
            button.clicked.connect(lambda _=False, i=i: self.functions[i]())
        self.space = QWidget()
        self.setLayout(column(self.space, row(None, *self.buttons, None), margins=(20, 0, 20, 26), gap=0))
        self.away = Button(icon="close", kind="band", tip=tr("play.look"), on=self.hide, height=36)
        self.away.setParent(self)
        self.hide()

    def show_sign(self, title, text, buttons, stars=None, facts=(), extra="", closes=False):
        """buttons: up to three (text, icon, function); the first is the main one. closes: the player can
        put the card away to look at the sheet."""
        self.functions = [data[2] for data in buttons]
        self.title, self.text, self.facts, self.stars, self.extra = title, text, list(facts), stars, extra
        self.away.setVisible(closes)
        for button, data in zip(self.buttons, list(buttons) + [None] * 3):
            button.setVisible(data is not None)
            if data:
                button.set_icon(data[1])
                button.setText(data[0])
        self.place()
        self.show()
        self.raise_()
        self.buttons[0].setFocus()
        slide(self, self._rise, 16.0, 0.0, 220)
        if stars is not None:
            slide(self, self._grow, 0.0, 3.0, 900)

    def _grow(self, value):
        self.grown = value
        self.update()

    def _rise(self, value):
        self.move(self.x(), round(self.top + value))

    def _lines(self):
        """Height of each part: stars, title, text, facts, extra."""
        text = theme.height(self.text, 16, 400, self.width() - 80) if self.text else 0
        return (60 if self.stars is not None else 0, 92, text + 14 if text else 0, 84 if self.facts else 0,
                42 if self.extra else 0)

    def place(self):
        """In the middle of the stage."""
        stage = self.parentWidget()
        width = min(stage.width() - 24, self.WIDE + 130 * bool(self.facts))
        self.setFixedWidth(width)
        self.space.setFixedHeight(round(sum(self._lines())) + 22)
        height = self.space.height() + 48 + 26
        self.top = max(0, (stage.height() - height) // 2)
        self.setGeometry((stage.width() - width) // 2, self.top, width, height)
        self.away.move(12 if right_to_left(self) else width - 12 - self.away.width(), 12)

    def paint(self, p):
        w, y = self.width(), 18.0
        theme.block(p, QRectF(self.rect()), theme.BLACK)
        stars, title, text, facts, extra = self._lines()
        if stars:
            for i in range(3):
                on = i < self.stars
                size = 27 * (min(1.0, max(0.0, self.grown - i)) if on else 1.0)
                p.setPen(Qt.NoPen)
                p.setBrush(theme.color("hue" if on else "#3A3D45"))
                p.drawPolygon(star(QPointF(w / 2 + (i - 1) * 68 * (-1 if right_to_left(self) else 1), y + 36), size))
            y += stars
        size = min(self.SIZE, self.SIZE * (w - 80) / theme.advance(self.title, self.SIZE, face=theme.TITLE))
        theme.write(p, QRectF(0, y, w, title), self.title, size, "hue", face=theme.TITLE, align=Qt.AlignHCenter)
        y += title
        if text:
            theme.paragraph(p, QRectF(40, y, w - 80, text - 14), self.text, 16, theme.WHITE, 400, Qt.AlignHCenter)
            y += text
        for i, (name, value) in enumerate(self.facts):
            box = span(self, w / 2 + (i - len(self.facts) / 2) * 138, 138, y)
            theme.write(p, QRectF(box.x(), y - 2, 138, 44), value, 30, theme.WHITE, face=FIGURES, align=Qt.AlignHCenter)
            theme.write(p, QRectF(box.x(), y + 42, 138, 24), name, 14, theme.FAINT, 400, align=Qt.AlignHCenter)
        y += facts
        if extra:
            width = theme.advance(self.extra, 15, 500) + 36
            theme.stroke(p, QRectF((w - width) / 2, y, width, 30), "hue")
            theme.write(p, QRectF(0, y, w, 30), self.extra, 15, theme.BLACK, 500, align=Qt.AlignHCenter)


class PlayPage(QWidget):
    """A game on a sheet: `load` opens it, `new_game` starts when the machine has read it, and `finish`
    shows the result. The page keeps its game when the user goes to another page and comes back."""

    def __init__(self, window):
        super().__init__()
        self.window_, self.session, self.engine = window, window.session, window.session.engine
        self.path, self.places, self.word_list, self.name = "", None, None, ""         # the open sheet, see load()
        self.ticket, self.shot, self.game, self.kept = 0, None, None, None
        self.trail, self.hinted, self.hint_left, self.falling = [], None, 0, []
        self.gone, self.result = 0, None                               # ticks without the paper; see finish()

        self.stage = Stage(draws=True, paper=True)
        self.stage.layers = [self.paint_hint, self.paint_trail, self.paint_falling]
        self.stage.resized.connect(self.resized)
        self.stage.pressed.connect(self.press)
        self.stage.moved.connect(self.move_to)
        self.stage.released.connect(self.release)
        self.sign = Sign(self.stage)

        self.mode = Segments([(m, tr("play." + m), i) for m, i in (("time", "timer"), ("machine", "robot"), ("calm", "calm"))],
                             "time", on=self.set_mode, size=15)
        self.level = Segments([(v, tr("play." + v), "") for v in ("easy", "medium", "hard")],
                              "medium", on=self.set_mode, size=15)
        self.level.hide()
        choose = Button(tr("play.sheet"), "sheet", "desk", tail="down", height=36)
        choose.setMenu(self.sheet_menu())
        self.tools, self.fixed = plain(row(None, self.level, 6, self.mode, 6, choose)), [self.level, self.mode]

        self.score, self.words = Score(), WordList(self.claim_absent, tr("play.decoy"))
        self.how, self.decoy = label(tr("play.how"), "small", wrap=True), label(tr("play.decoy"), "small", wrap=True)
        self.hint = Button(tr("play.hint"), "bulb", "main", tr("play.hint_tip", n=HINT), self.give_hint, 48)
        self.pause = Button(tr("play.pause"), "pause", "main", on=self.toggle, height=48)
        self.give_up = Button(tr("play.give_up"), "eye", "desk", on=self.show_answers, height=42)
        keys = row(self.hint, self.pause)
        for i in (0, 1):
            keys.setStretch(i, 1)
        self.side = plain(column(self.score, card(column(scrolling(self.words), self.how, self.decoy, gap=6,
                                                         margins=(16, 16, 16, 14))), keys, self.give_up), SIDE)
        self.side.layout().setStretch(1, 1)
        self.work = plain(row(self.stage, self.side, margins=(EDGE, 0, EDGE, EDGE)))
        self.work.layout().setStretch(0, 1)

        here = texts.language()
        there = "en" if here == "ar" else "ar"
        self.opening = Opening("play", [("play.random", "dice", lambda: self.random_sheet(here)),
                                        ("play.foreign", "dice", lambda: self.random_sheet(there)),
                                        ("play.picture", "image", self.choose_file),
                                        ("play.camera", "camera", self.use_camera)], window, self.load_example)
        self.views = QStackedLayout(self)
        for widget in (self.opening, self.work):
            self.views.addWidget(widget)

        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.tick)
        self.engine.opened.connect(self.opened)
        self.nothing()

    def sheet_menu(self):
        menu = drop_menu(self, "play")
        for language in (("ar", "en") if texts.language() == "ar" else ("en", "ar")):
            menu.addAction(tr("play.random_" + language), lambda v=language: self.random_sheet(v))
        menu.addSeparator()
        menu.addAction(tr("play.from_solve"), self.window_.play_current)
        menu.addAction(tr("play.picture"), self.choose_file)
        menu.addAction(tr("play.camera"), self.use_camera)
        menu.addAction(tr("solve.examples")).setEnabled(False)
        for example in examples.available():
            if example.note != "old_note":
                menu.addAction(tr("example." + example.name), lambda e=example: self.load_example(e))
        return menu

    # ---------- which sheet ----------
    def nothing(self, text=""):
        """No sheet to play on: the choice of one. text: says why the last one was no good."""
        self.path, self.game, self.shot, self.kept = "", None, None, None
        self.timer.stop()
        self.sign.hide()
        self.stage.veil = False
        self.stage.clear()
        self.views.setCurrentWidget(self.opening)
        if text:
            self.window_.toast(text, "warn")
        self.refresh()

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("solve.open_picture"), "", file_filter("solve.pictures", PICTURES))
        if path:
            self.load_file(path)

    def load_file(self, path):
        """A picture with a word list beside it, or with the present word list."""
        found = self.session.words_beside(path)
        if found:
            self.session.load_words(found)
        self.load(path)

    def use_camera(self):
        self.load(str(self.session.settings["camera"]))

    def load_example(self, example):
        with self.engine.together():
            self.session.load_words(example.words_path, example.free_path)
            self.load(example.path, name=tr("example." + example.name))

    def random_sheet(self, language):
        """A new sheet with a ready word list; the machine reads it like any other."""
        ready = random.choice(list(maker.THEMES[language].values()))
        words = random.sample(ready, 9)
        size = random.choice((10, 11, 12))
        self.play_sheet(maker.make(words[:8], size, "medium" if size < 12 else "hard", words[8:],
                                   title=texts.TEXTS["make.title_text"][texts.LANGUAGES.index(language)]))

    def play_sheet(self, sheet, free_path=False):
        """A Sheet of maker.py. Its true places are known, so the machine cannot judge wrongly."""
        with self.engine.together():
            self.session.set_words(sheet.words, "", free_path)
            self.load_frame(sheet_print.to_picture(sheet, words=False), {w: [p] for w, p in sheet.places.items()},
                            tr("play.random"))

    def load_frame(self, frame, places, name=""):
        """A picture that is not a file yet."""
        path = os.path.join(self.session.folder.name, "sheet.png")
        write_picture(path, frame)
        self.load(path, places, name=name)

    def load(self, path, places=None, kept=None, name=""):
        """Open the source; its words are those of the session. places: {word: [path]} when they are
        known before. kept: a game on this sheet that goes on. name: what the user calls the sheet."""
        self.path, self.places, self.word_list, self.name = path, places, self.session.word_list, name
        self.shot, self.game, self.kept, self.trail, self.hint_left, self.result = None, None, kept, [], 0, None
        self.sign.hide()
        self.timer.stop()
        self.views.setCurrentWidget(self.work)
        self.stage.veil = True
        self.stage.clear("wait", tr("play.reading"))
        with self.engine.together():
            self.equip()
            self.engine.claim({})                             # no lines: the player searches
            self.engine.focus(None)
            self.ticket = self.engine.open(path)
        self.refresh()

    def equip(self):
        """How this page wants its picture: of a photo mainly the letters, a printed sheet as a whole."""
        self.engine.set("near", self.places is None and kind_of(self.path) == "pictures")
        self.engine.set("tone", tone_of("play"))
        self.engine.set("show_letters", False)
        self.engine.set("show_numbers", False)

    def opened(self, info):
        if info["ticket"] == self.ticket and info["kind"] is None:
            self.nothing()

    def show_shot(self, shot):
        """What the engine sends. The game starts as soon as the sheet is read."""
        if shot.ticket != self.ticket or not self.path:
            return
        self.shot = shot
        self.stage.set_image(shot.image, shot.unit, origin=shot.origin)
        if self.game is not None:
            self.learn(shot.hits)
        elif shot.state == "TRACK" and shot.matrix and (shot.votes is None or shot.votes[0] >= ENOUGH):
            if self.kept:
                self.go_on_with(self.kept)
            elif self.places or any(shot.hits.values()):
                self.new_game()
            else:
                self.nothing(tr("say.no_words"))
        elif shot.state == "SEARCH" and shot.kind == "pictures":
            self.nothing(tr("play.unread"))

    def learn(self, hits):
        """The more often a moving sheet is read, the more words the machine may find."""
        if self.places is None:
            for word, found in hits.items():
                if found and not self.game.places.get(word) and word not in self.game.claims:
                    self.game.places[word] = [path for path, _ in found]

    # ---------- the game ----------
    def set_mode(self, _=None):
        """Another kind of game: the same sheet from the start."""
        self.level.setVisible(self.mode.value == "machine")
        if self.game:
            self.new_game()

    def new_game(self):
        places = self.places or {w: [path for path, _ in hits] for w, hits in self.shot.hits.items()}
        self.game = Game(self.session.words, places, self.mode.value, self.level.value)
        self.hinted, self.trail, self.falling, self.gone, self.result = None, [], [], 0, None
        self.timer.start()
        self.stage.veil = True
        how = tr("play.how_free" if self.session.free_path else "play.how")
        best = self.session.best_time(self.key())[0]
        self.sign.show_sign(tr("play.ready"), tr("play.hidden", words=texts.words(len(self.session.words))) + ". " + how,
                            [(tr("play.start"), "play", self.start)],
                            extra=tr("play.best", time=time_text(best)) if best and self.mode.value != "calm" else "")
        self.how.setText(how)
        self.refresh()

    def go_on_with(self, game):
        """Back from another page: the old game, still paused."""
        self.game, self.kept = game, None
        self.timer.start()
        self.hold()

    def key(self):
        """Best times are kept for each kind of game, size of sheet and number of words."""
        return f"{self.mode.value}-{len(self.shot.matrix)}-{len(self.session.words)}"

    def start(self):
        """Begin, or go on after a pause."""
        self.sign.hide()
        self.stage.veil, self.gone = False, 0
        self.game.start()
        self.refresh()
        self.window_.setFocus()

    def hold(self):
        """Pause. The sheet cannot be studied meanwhile."""
        self.game.pause()
        self.stage.veil = True
        self.sign.show_sign(tr("play.paused"), "", [(tr("play.go_on"), "play", self.start)])
        self.refresh()

    def toggle(self):
        """The button and the space key."""
        if self.game and not self.game.over:
            self.hold() if self.game.running else self.start()

    def tick(self):
        """Ten times a second: the clock, the machine and the things that move."""
        game = self.game
        if game is None:
            return
        if not game.over:
            self.watch_paper()
        word = game.tick()
        if word:
            sounds.play("machine")
            self.window_.toast(tr("play.machine_took", word=word), "robot")
            self.after_claim()
        if self.hint_left > 0:
            self.hint_left -= 1
            self.stage.update()
        if self.falling:
            self.falling = [(x, y + v, v + .25, angle + turn, turn, color) for x, y, v, angle, turn, color in self.falling
                            if y < self.stage.height() + 40]
            self.stage.update()
        self.timer.setInterval(33 if self.falling else 100)
        self.score.update()

    def watch_paper(self):
        """A live game waits while the paper is out of the picture, and goes on by itself."""
        if self.shot.kind == "pictures":
            return
        if self.shot.state == "TRACK":
            if self.gone > GONE:
                self.start()
            self.gone = 0
        elif self.game.running or self.gone > GONE:
            self.gone += 1
            if self.gone == GONE + 1:
                self.game.pause()
                self.sign.show_sign(tr("play.paused"), tr("play.bring_back"),
                                    [(tr("play.give_up"), "eye", self.show_answers)])
                self.refresh()

    def after_claim(self):
        """A word has got an owner: a new line, a new list, perhaps the end."""
        self.refresh()
        if self.game.over:
            self.finish()

    def refresh(self):
        """Lines, word list, points and buttons."""
        game, words = self.game, []
        claims = game.claims if game else {}
        self.engine.claim({w: (path, who != PLAYER) for w, (who, path) in claims.items()})
        for word, color in zip(self.session.words, palette(len(self.session.words), ink=True)):
            who, path = claims.get(word, (None, None))
            state = ("open" if who is None else "machine" if who == MACHINE else "given" if who == NOBODY else
                     "found" if path else "absent")
            words.append(Word(word, theme.bgr(MACHINE_COLOR if state in ("machine", "given") else color), state))
        self.words.set_words(words)
        self.score.show_game(game)
        running = bool(game) and game.running
        for button, on in ((self.hint, running), (self.pause, running), (self.give_up, running or bool(self.result))):
            button.setEnabled(on)
        self.give_up.setText(tr("play.result" if self.result else "play.give_up"))

    def give_hint(self):
        found = self.game.hint()
        if found:
            self.hinted, self.hint_left = found[1], 40
            sounds.play("hint")
            self.score.update()
            self.stage.update()

    def show_answers(self):
        """The button under the word list. At the end it brings the card with the result back."""
        if self.result:
            return self.show_result(self.result)
        self.sign.hide()
        self.game.give_up()
        self.after_claim()

    def finish(self):
        game = self.game
        self.trail, self.hinted = [], None
        mine, its = game.count(PLAYER), game.count(MACHINE)
        if game.gave_up:
            title = tr("play.end_shown")
        elif game.mode == "machine":
            title = tr("play.end_beat" if mine > its else "play.end_even" if mine == its else "play.end_lost")
        else:
            title = tr("play.end_won")
        facts = [(tr("play.found_by_you"), f"{mine}/{len(game.words)}"),
                 (tr("play.clock"), time_text(game.elapsed)), (tr("play.score"), str(game.score)),
                 (tr("play.hints"), str(game.hints)), (tr("play.misses"), str(game.misses))]
        best = game.won and game.mode != "calm" and self.session.best_time(self.key(), game.elapsed)[1]
        sounds.play("won" if game.won else "lost" if game.mode == "machine" and its > mine else "hint")
        if game.won:
            colors = [theme.bgr(c) for c in palette(8, ink=True)]
            self.falling = [(random.uniform(0, self.stage.width()), random.uniform(-300, -20), random.uniform(1, 5),
                             random.uniform(0, 180), random.uniform(-6, 6), random.choice(colors)) for _ in range(46)]
        result = dict(title=title, text="", facts=facts, stars=None if game.gave_up else game.stars,
                      extra=tr("play.new_best") if best else "", closes=True,
                      buttons=[(tr("play.other"), "dice", self.another), (tr("play.again"), "restart", self.new_game),
                               (tr("play.how_solved"), "lab", lambda: self.engine.freeze(self.name))])
        # the lines stay in view for a moment before the card comes
        QTimer.singleShot(2200 if game.gave_up else 900, lambda: self.game is game and self.show_result(result))

    def show_result(self, result):
        self.result = result
        self.sign.show_sign(**result)
        self.refresh()

    def another(self):
        self.random_sheet("ar" if arabic.is_arabic(self.session.words) else "en")

    # ---------- the mouse on the paper ----------
    def playing(self):
        """Can the mouse mark letters now?"""
        return self.game is not None and self.game.running and self.shot.spots is not None

    def press(self, x, y):
        cell = nearest_cell(self.shot.spots, x, y) if self.playing() else None
        self.trail = [cell] if cell else []
        self.stage.update()

    def move_to(self, x, y):
        if not self.trail or not self.playing():
            return
        rows, cols = self.shot.spots.shape[:2]
        free = self.session.free_path
        cell = nearest_cell(self.shot.spots, x, y, .62 if free else 40)
        if cell is None:
            return
        if not free:
            self.trail = line_between(self.trail[0], cell, rows, cols)
        elif len(self.trail) > 1 and cell == self.trail[-2]:
            self.trail.pop()                                   # one step back
        elif cell not in self.trail and max(abs(cell[0] - self.trail[-1][0]), abs(cell[1] - self.trail[-1][1])) == 1:
            self.trail.append(cell)
        self.stage.update()

    def release(self):
        trail, self.trail = self.trail, []
        self.stage.update()
        if len(trail) < 2 or not self.playing():
            return
        result, _ = self.game.find(trail)
        if result == "found":
            sounds.play("found")
            self.after_claim()
        elif result == "wrong":
            sounds.play("wrong")
            self.score.update()

    def claim_absent(self, word):
        """A click on a word of the list: "this one is not on the sheet"."""
        if not self.playing() or word in self.game.claims:
            return
        if self.game.not_there(word):
            sounds.play("found")
            self.window_.toast(tr("play.absent_right", word=word), "good")
            self.after_claim()
        else:
            sounds.play("wrong")
            self.words.shake(word)
            self.window_.toast(tr("play.absent_wrong", word=word), "eye")
            self.score.update()

    # ---------- painted over the paper ----------
    def _places(self, cells):
        return [self.stage.place(*self.shot.spots[r, c]) for r, c in cells]

    def _size(self, cell):
        return cell_size(self.shot.spots, *cell) * self.stage.factor()

    def paint_trail(self, p, stage):
        """The highlighter of the player: it darkens the paper like ink does."""
        if not self.trail or self.shot is None or self.shot.spots is None:
            return
        rows, cols = self.shot.spots.shape[:2]
        if any(r >= rows or c >= cols for r, c in self.trail):
            return
        points = self._places(self.trail)
        p.setCompositionMode(QPainter.CompositionMode_Multiply)
        p.setPen(QPen(theme.color(theme.HUES["home"]), .74 * self._size(self.trail[0]), Qt.SolidLine, Qt.RoundCap,
                      Qt.RoundJoin))
        p.drawPolyline(points if len(points) > 1 else [points[0], points[0] + QPointF(.1, 0)])

    def paint_hint(self, p, stage):
        if self.hint_left <= 0 or not self.hinted or self.shot is None or self.shot.spots is None:
            return
        beat = .5 + .12 * math.sin(self.hint_left * .9)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(theme.color(theme.THEMES["light"]["bad"]), 5))
        radius = beat * self._size(self.hinted)
        p.drawEllipse(self._places([self.hinted])[0], radius, radius)

    def paint_falling(self, p, stage):
        """Pieces of highlighter for the winner."""
        p.setPen(Qt.NoPen)
        for x, y, _, angle, _, color in self.falling:
            p.save()
            p.translate(x, y)
            p.rotate(angle)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(-13, -5, 26, 10), 5, 5)
            p.restore()

    # ---------- coming and going ----------
    def resized(self, w, h):
        self.sign.place()
        if self.isVisible():
            self.engine.set_room(w, h)

    def enter(self):
        if not self.path:
            return
        self.engine.set_room(*self.stage.pixels())
        self.session.set_words(*self.word_list)                # another page may have used other words
        if self.engine.tickets != self.ticket:                 # and another source
            started = self.game and self.game.elapsed and not self.game.over
            self.load(self.path, self.places, self.game if started else None, self.name)
        elif self.game:
            self.refresh()
            self.timer.start()
            self.engine.play(True)

    def hand_over(self, page):
        """The pages are built anew in another language or look: the new one goes on with this sheet."""
        page.path, page.places, page.word_list, page.name = self.path, self.places, self.word_list, self.name
        page.game, page.shot = self.game, self.shot
        page.mode.set_value(self.mode.value)
        page.level.set_value(self.level.value)
        page.level.setVisible(self.mode.value == "machine")

    def leave(self):
        self.timer.stop()
        if self.game and self.game.running:
            self.hold()
        self.engine.play(False)

    def set_full(self, on):
        self.side.setVisible(not on)
        self.work.layout().setContentsMargins(*((0, 0, 0, 0) if on else (EDGE, 0, EDGE, EDGE)))

    def close_page(self):
        self.timer.stop()
