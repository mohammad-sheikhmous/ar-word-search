"""The engine: a thread that reads the source, runs the tracker and draws the lines.

The windows never touch a frame while it is being worked on. They call methods like open(), play()
or focus(); these are done between two frames. The other way, the engine hands over a Shot (the
picture as large as it is shown, and everything the windows want to know about it) and sends the
signal `ready`. If a window is slower than the camera, it simply gets the newest Shot.
"""
import ctypes
import os
import sys
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from ar_wordsearch.grid import rect, transform
from ar_wordsearch.overlay import Overlay, brackets, outline, palette, project
from ar_wordsearch.tracker import READ, TRACK, VOTES, Tracker

from .board import Board, figure
from .media import Media, write_picture
from .reading import reading_process
from .solver import Solved, read_sheet, spots

FRAME = 1 / 45                   # seconds between two pictures while only the drawing moves
GROW = 46.0                      # letters per second: how fast a new line is drawn
SNAP, NEARER, SLOWER = .09, .2, .9        # seconds: the corners jump to the grid; the view goes to it, on a video
LARGEST = 3.0                    # px of the window for one px of the frame, not more
CLOSING = 30_000                 # ms: how long a closed window waits for its threads. Qt ends the program with an
                                 # error when a thread is still running, and a busy computer needs seconds for one step
ALONE = 1.2                      # seconds without the paper until the view goes back to the whole frame
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOTS = os.path.join(HERE, "snapshots")
MACHINE_COLOR = (204, 194, 186)  # BGR: what the machine claims in the game, and what nobody found


def around(points, size, room, fill=.9):
    """(x, y, width, height): the part of a picture of this size in which these points fill the room."""
    low, high = points.min(axis=0), points.max(axis=0)
    wide, tall = (high - low) / fill
    tall = min(max(tall, wide * room[1] / room[0]), size[1])
    wide = min(tall * room[0] / room[1], size[0])
    x, y = (min(max(m - n / 2, 0), all_ - n) for m, n, all_ in zip((low + high) / 2, (wide, tall), size))
    return np.float64([x, y, wide, tall])


@dataclass
class Shot:
    """What a window shows at one moment. Positions are px of the full frame."""
    image: QImage
    pixels: np.ndarray           # the memory of the image: it must live as long as the image
    unit: float                  # px of the image for one px of the frame
    origin: tuple                # the place in the frame of the upper left corner of the image
    ticket: int                  # number of the source, see Engine.open
    order: int                   # see Engine.take
    kind: str                    # of the source
    state: str
    position: int = 0
    length: int = 0
    fps: float = 0.0             # pictures per second, median of the last 30
    rate: float = 30.0           # of the video file
    playing: bool = False
    ms: dict = field(default_factory=dict)
    spots: np.ndarray = None     # the middle of every letter, in reading order
    matrix: list = None
    hits: dict = field(default_factory=dict)
    drawn: dict = field(default_factory=dict)        # {word: how much of its line is drawn, 0..1}
    votes: tuple = None          # (fewest, wanted)
    points: np.ndarray = None    # points that the tracker follows
    numbers: dict = field(default_factory=dict)
    choices: dict = field(default_factory=dict)      # {word: "2/3"}: free paths with several ways


class Engine(QThread):
    ready = Signal()             # take() has a new Shot
    opened = Signal(object)      # dict(ticket, kind, name, path, length); kind None: it failed
    frozen = Signal(object)      # answer to freeze(): dict(frame, name, live)
    saved = Signal(str, QImage)  # answer to snapshot(): the file, and the picture in it, small
    problem = Signal(str)        # name of a text for the user

    def __init__(self, words=(), free_path=False):
        super().__init__()
        self.words, self.free_path, self.mirror = list(words), free_path, False
        self.lock, self.calls, self.stopping = threading.Condition(), deque(), False
        self.pool, self.warm = reading_process()
        self.media = self.frame = self.source = self.overlay = None
        self.tickets = self.ticket = 0           # given so far, and that of the open source
        self.orders = self.order = 0             # the same for new words and new beginnings, see take()
        self.playing, self.speed, self.loop, self.due = False, 1.0, False, 0.0
        self.room = (960, 540)                   # px that the picture may take
        self.only, self.claims = None, None      # see focus() and claim()
        self.show_numbers = self.show_letters = False
        self.near, self.tone = False, (255, 176, 93)       # show the grid large; colour of the corners (BGR)
        self.quick = False                       # the page has shown this source before: nothing grows again
        self.shot, self.waiting = None, False    # waiting: `ready` was sent and nobody took the shot
        self.board = Board()
        self._clear()

    def _clear(self):
        self.periods, self.last, self.grown = deque(maxlen=30), None, {}
        self.follow = deque([0.0], maxlen=30)    # ms that the tracking of a frame takes
        self.busy = self.redraw = self.stale = False
        self.job = None                          # the letters of a picture are being read
        self.base = self.base_of = self.copy = None        # the frame in the size of the window
        self.part, self.away = None, 1.0         # what is shown of the frame; the corners: 0 at the grid
        self.fine = 1                            # see Board.update
        self.shown = self.seen = time.perf_counter()       # the last picture, and the last one with paper

    # ---------- called by the windows ----------
    def call(self, function, *args):
        """Do this in the engine's thread, before the next frame."""
        with self.lock:
            self.calls.append((function, args))
            self.lock.notify()

    @contextmanager
    def together(self):
        """All calls inside are done in one go. So another picture with other words does not begin with
        solving the old picture once more."""
        with self.lock:
            yield

    def take(self):
        """The newest Shot. None when other words or a new beginning were asked for and it is still an
        older one: so nobody ever sees old results with a new word list."""
        self.waiting = False
        return self.shot if self.shot is not None and self.shot.order == self.orders else None

    def open(self, path, position=0, play=True, quick=False):
        """Returns the ticket of this source. Every Shot carries the ticket of its source: so a page
        never takes a late picture of the source before for its own. quick: only the result, at once."""
        self.tickets += 1
        self.call(self._open, path, position, play, quick, self.tickets)
        return self.tickets

    def close_source(self):
        self.call(self._close)

    def set_words(self, words, free_path):
        self.orders += 1
        self.call(self._set_words, list(words), free_path, self.orders)

    def play(self, on):
        self.call(self._play, on)

    def seek(self, position):
        self.call(self._seek, position)

    def step(self, count):
        self.call(lambda: (self._play(False), self._seek(self.media.position + count)) if self.media else None)

    def set_room(self, width, height):
        self.call(self._change, "room", (max(width, 64), max(height, 64)))

    def focus(self, word):
        """Show only the line of this word; None: all lines."""
        self.call(self._change, "only", word)

    def claim(self, claims):
        """The game: show only these lines, {word: (path, by the machine?)}. None: no game."""
        self.call(self._change, "claims", claims)

    def set(self, name, value):
        """speed, loop, mirror, near, tone, show_numbers, show_letters."""
        self.call(self._change, name, value)

    def reset(self):
        self.orders += 1
        self.call(self._reset, self.orders)

    def next_path(self):
        self.call(lambda: self._change("redraw", self.overlay.next_path(self.source) if self.overlay else None))

    def freeze(self, name=""):
        """name: what the page calls its source; else the name of the file."""
        self.call(self._freeze, name)

    def snapshot(self):
        self.call(self._snapshot)

    def stop(self):
        with self.lock:
            self.stopping = True
            self.lock.notify()
        self.wait(CLOSING)
        self.pool.shutdown(wait=False, cancel_futures=True)

    # ---------- the loop ----------
    def run(self):
        cv.setNumThreads(2)                      # the other cores are for the reader and the windows
        if sys.platform == "win32":              # else every wait takes up to 15 ms too long
            ctypes.windll.winmm.timeBeginPeriod(1)
        while not self.stopping:
            with self.lock:
                if not self.calls:
                    pause = self._pause()
                    if pause is None or pause > 0:
                        self.lock.wait(pause)
                calls, self.calls = self.calls, deque()
            try:
                for function, args in calls:
                    function(*args)
                if self.stale:                   # other words, and no other source came after them
                    self._start()
                if self.media is None:
                    continue
                fresh = self._advance() or self._collect()
                if self.frame is not None and (fresh or self.redraw or self.busy):
                    self._show()
            except Exception:                    # one bad frame must not end the application
                traceback.print_exc()
                self._close()
                self.problem.emit("engine_error")
        self._close()

    def _pause(self):
        """Seconds until there is something to do; None: until somebody calls."""
        if self.media is None:
            return None
        if self.playing:                         # Media.read waits for the camera
            return max(0.0, self.due - time.perf_counter()) if self.media.timed else 0
        return 0 if self.redraw else max(0.0, self.shown + FRAME - time.perf_counter()) if self.busy else None

    def _advance(self):
        """Read and solve the next frame if it is time for one."""
        if not self.playing or self.media.kind == "pictures":
            return False
        if self.media.timed:
            now, period = time.perf_counter(), 1 / (self.media.fps * self.speed)
            if now < self.due - .001:
                return False
            late = int((now - self.due) / period) if self.due else 0
            if late > 0:
                self.media.skip(min(late, 5))    # like a camera: what comes too late is not shown
            self.due = max(self.due + (late + 1) * period, now)
        frame = self.media.read()
        if frame is None:
            return self._no_frame()
        self._solve(frame)
        return True

    def _no_frame(self):
        if self.media.kind == "camera":
            self.problem.emit("camera_silent")
            self.playing = False
        elif self.loop:
            self.media.seek(0)
        else:
            self.playing = False
        self.redraw = True
        return False

    def _solve(self, frame):
        if self.mirror and self.media.kind == "camera":
            frame = cv.flip(frame, 1)
        started = time.perf_counter()
        self.frame = frame
        self.source.update(frame)
        now = time.perf_counter()
        self.update_ms = 1000 * (now - started)
        if self.last is not None:
            self.periods.append(now - self.last)
        self.last = now
        if self.source.state == TRACK:
            self.follow.append(self.source.ms.get("flow", 0) + self.source.ms.get("similarity", 0))

    # ---------- what the calls do ----------
    def _change(self, name, value):
        setattr(self, name, value)
        if name in ("only", "claims"):
            self.grown = {word: n for word, n in self.grown.items() if value is not None}
        self.redraw = True

    def _open(self, path, position, play, quick, ticket):
        self._close()
        self.ticket, self.quick = ticket, quick
        try:
            self.media = Media(path)
        except (OSError, cv.error) as error:
            print(error, file=sys.stderr)
            self.opened.emit(dict(ticket=ticket, kind=None, path=path))
            self.problem.emit("camera_failed" if path.isdigit() else "open_failed")
            return
        media = self.media
        self.opened.emit(dict(ticket=ticket, kind=media.kind, name=media.name, path=path, length=media.length))
        self._start()
        if media.kind == "pictures" or position or not play:
            self._seek(position)
        self._play(play)

    def _close(self):
        if self.media is not None:
            self.media.close()
        self.media = self.frame = self.source = self.overlay = None
        self.playing = False
        self._clear()

    def _start(self):
        """Forget the results and begin with the same source."""
        self._clear()
        if self.media is None:
            return
        self.overlay = Overlay(self.words, ink=True)
        self.overlay.canvas.figure = figure
        self.update_ms, self.due = 0.0, 0.0
        if self.media.kind == "pictures":
            if self.frame is not None:
                self._solve_picture()
            return
        self.source = Tracker(self.words, threaded=False, free_path=self.free_path)
        self.source.pool = self.pool
        self.source._report = lambda: None                # no printing: there is a window
        if self.frame is not None and not self.playing:
            self.redraw = True

    def _reset(self, order):
        self.order = order
        self._start()

    def _set_words(self, words, free_path, order):
        self.order, self.redraw = order, True
        if (words, free_path) != (self.words, self.free_path):
            self.words, self.free_path, self.only = words, free_path, None
            self.stale = True

    def _play(self, on):
        if self.media is None or self.media.kind == "pictures":
            return
        if on and self.media.kind == "video" and self.media.position >= self.media.length - 1:
            self.media.seek(0)
        self.playing, self.due, self.last, self.redraw = on, 0.0, None, True

    def _seek(self, position):
        if self.media is None or not self.media.length:
            return
        self.media.seek(position)
        frame = self.media.read()
        if frame is None:
            self.problem.emit("open_failed")
            return
        self.due = 0.0
        if self.media.kind == "video":
            self._solve(frame)
            self.last = None                              # a jump is not a slow frame
            self.redraw = True
        else:
            self.frame = frame
            self._start()

    def _solve_picture(self):
        """Show the picture at once and look for the grid. The letters are read in the other process;
        meanwhile the view goes near to the grid."""
        self.source = Solved(self.frame, self.words, self.free_path, now=False)
        self._show()
        started = time.perf_counter()
        self.source.look(self.frame)
        self.update_ms = 1000 * (time.perf_counter() - started)
        if self.source.quad is not None:
            self.job = self.pool.submit(read_sheet, self.source.straight, self.words, self.free_path)
            self.job.add_done_callback(lambda _: self.call(lambda: None))        # wakes the loop
        self.redraw = True

    def _collect(self):
        """Has the other process read the picture?"""
        if self.job is None or not self.job.done():
            return False
        (result, ms), self.job = self.job.result(), None
        self.source.take(result)
        self.update_ms += ms
        return True

    def _freeze(self, name):
        """The frame as it came from the source, and what the tracker knows, for the pipeline viewer."""
        if self.frame is None:
            self.problem.emit("nothing_open")
            return
        live, t = None, self.source
        if self.media.kind != "pictures" and t.state == TRACK and t.img_pts is not None:
            live = dict(quad=t.quad.copy(), points=t.img_pts.copy(), votes=np.array(t.count, float), most=VOTES,
                        error=t.error, ms=float(np.median(self.follow)),
                        detections=100 * t.detections / max(1, t.frames))
        self.frozen.emit(dict(frame=self.frame, name=name or self.media.name, live=live, position=self.media.position,
                              kind=self.media.kind))

    def _snapshot(self):
        """The raw frame (read_snapshots.py measures the accuracy on it) and the solved one."""
        if self.frame is None:
            return
        os.makedirs(SNAPSHOTS, exist_ok=True)
        name = os.path.join(SNAPSHOTS, "snapshot_" + time.strftime("%Y%m%d_%H%M%S"))
        view = self.frame.copy()
        self._draw(view, self.overlay.quad, *self._wanted())
        if write_picture(name + ".png", self.frame) and write_picture(name + "_result.png", view):
            small = cv.resize(view, (round(120 * view.shape[1] / view.shape[0]), 120), interpolation=cv.INTER_AREA)
            self.saved.emit(name + "_result.png", QImage(small.tobytes(), *small.shape[1::-1], 3 * small.shape[1],
                                                         QImage.Format_BGR888).copy())
        else:
            self.problem.emit("save_failed")

    # ---------- the picture for the window ----------
    def _wanted(self):
        """(hits to draw, one colour per word)."""
        colors = palette(len(self.words), ink=True)
        if self.source.state != TRACK:
            return {}, colors
        if self.claims is not None:
            colors = [MACHINE_COLOR if self.claims.get(w, (None, False))[1] else color
                      for w, color in zip(self.words, colors)]
            return {w: [(path, 0)] for w, (path, _) in self.claims.items() if path}, colors
        hits = self.overlay.shown_hits(self.source)
        return ({self.only: hits.get(self.only, [])} if self.only else hits), colors

    def _growing(self, hits, seconds):
        """The lines are drawn letter by letter, one word after the other. Returns (what is drawn, how much
        of every line: 0..1)."""
        out, parts, budget = {}, {}, 1e9 if self.quick else GROW * seconds
        self.grown = {w: n for w, n in self.grown.items() if hits.get(w)}
        for word in self.words:
            if not hits.get(word):
                continue
            longest = max(len(path) for path, _ in hits[word])
            before = self.grown.get(word, 0)
            now = min(longest, before + budget)
            budget -= now - before
            self.grown[word], parts[word] = now, now / longest
            if now > 0:
                out[word] = [(path[:int(np.ceil(now))], swaps) for path, swaps in hits[word]]
        return out, parts

    def _goal(self, quad, now):
        """The part of the frame that should be shown: all of it, or the grid as large as the room."""
        t, (h, w) = self.source, self.frame.shape[:2]
        if self.near and quad is not None:
            H = cv.getPerspectiveTransform(rect(t.rows, t.cols), np.float32(quad))
            return around(transform(outline(t.rows, t.cols, t.bend), H), (w, h), self.room)
        if self.near and self.part is not None and now - self.seen < ALONE:
            return self.part                                      # the paper may come back at once
        return np.float64([0, 0, w, h])

    def _move(self, quad, now, seconds):
        """The view and the four corners go to the grid. Returns whether they are still on their way."""
        h, w = self.frame.shape[:2]
        if quad is not None:
            self.seen = now
        if self.part is None:
            self.part = np.float64([0, 0, w, h])
        goal, still = self._goal(quad, now), self.media.kind == "pictures"
        self.scale = min(self.room[0] / goal[2], self.room[1] / goal[3], LARGEST)      # when it has arrived
        if still:
            goal[:2] = np.round(goal[:2] * self.scale) / self.scale                    # whole px: then it is sharp
        way, time_ = goal - self.part, NEARER if still else SLOWER
        if self.quick or np.abs(way).max() * self.scale < .6:
            self.part, moves = goal, False
        else:
            self.part, moves = self.part + (1 - np.exp(-seconds / time_)) * way, True
        self.away = 1.0 if quad is None else 0.0 if self.quick or self.away < .02 else self.away * np.exp(-seconds / SNAP)
        return moves or 0 < self.away < 1

    def _render(self, s, size):
        """The shown part of the frame in the size of the window, still without lines."""
        still, (x, y, wide, high), (h, w) = self.media.kind == "pictures", self.part, self.frame.shape[:2]
        key = id(self.frame), size, x, y
        if key == self.base_of:
            return
        self.base_of = key
        if (wide, high) == (w, h):
            # the average of an area is the best way to shrink, but on a video it costs 3 ms more
            fine = cv.INTER_AREA if s < (1 if still else .5) else cv.INTER_LINEAR
            self.base = cv.resize(self.frame, size, interpolation=fine)
            return
        frame, k = self.frame, 1.0
        if still and self.scale < 1:                              # shrink it well, once, and move only that copy
            k = self.scale
            if self.copy is None or self.copy[0] != k:
                self.copy = k, cv.resize(frame, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
            frame = self.copy[1]
        move = np.float64([[s / k, 0, s * (.5 / k - x) - .5], [0, s / k, s * (.5 / k - y) - .5]])
        self.base = cv.warpAffine(frame, move, size, flags=cv.INTER_CUBIC if still and s > 1 else cv.INTER_LINEAR,
                                  borderMode=cv.BORDER_REPLICATE)

    def _draw(self, view, quad, hits, colors, s=1.0, origin=(0, 0)):
        """The lines, or the tiles of the board, and the four corners. s, origin: which part of the frame
        the view shows, and how large."""
        t = self.source
        if quad is None:
            return
        rows, cols, at = t.rows, t.cols, np.float32((quad - origin) * s + (s - 1) / 2)
        if t.state == TRACK:
            layer = self.board if self.show_letters else self.overlay.canvas
            if self.show_letters:
                self.fine = max(self.fine, 1 + (s * t.cell_px() > 62))
                layer.update(t, hits, self.words, colors, self.show_numbers, self.fine)
            else:
                layer.show_numbers = self.show_numbers
                layer.update(rows, cols, t.turn, hits, self.words, t.bend, t.free_path, colors)
            project(view, layer, at, rows, cols, t.covered)
        brackets(view, at, rows, cols, t.bend, self.tone, .34 + 1.4 * self.away)

    def _show(self):
        self.redraw = False
        media, t, now = self.media, self.source, time.perf_counter()
        if self.quick and media.kind == "pictures" and t.state == READ:
            return                                                # the page still shows the last result
        seconds, self.shown = min(.06, now - self.shown), now
        quad = self.overlay.follow(t)
        self.busy = self._move(quad, now, seconds) or self.job is not None
        x, y, wide, high = self.part
        s = min(self.room[0] / wide, self.room[1] / high, LARGEST)
        size = max(1, round(wide * s)), max(1, round(high * s))
        self._render(s, size)
        started = time.perf_counter()
        view, (hits, colors) = self.base.copy(), self._wanted()
        hits, parts = self._growing(hits, seconds)
        self.busy |= any(part < 1 for part in parts.values())
        self._draw(view, quad, hits, colors, s, (x, y))
        pixels = cv.cvtColor(view, cv.COLOR_BGR2BGRA)
        image = QImage(pixels.data, size[0], size[1], 4 * size[0], QImage.Format_RGB32)
        draw_ms = 1000 * (time.perf_counter() - started)
        if t.state == TRACK:
            self.quick = False
        shot = Shot(image, pixels, s, (x, y), self.ticket, self.order, media.kind, t.state, max(0, media.position),
                    media.length, 1 / max(float(np.median(self.periods)), 1e-6) if self.periods else 0.0,
                    media.fps, self.playing, dict(update=self.update_ms, draw=draw_ms, **getattr(t, "ms", {})))
        shot.drawn = parts
        shot.spots = spots(t, self.overlay.quad)
        shot.matrix, shot.hits = t.matrix, dict(t.hits) if t.state == TRACK else {}
        if shot.spots is not None:
            shot.numbers = dict(rows=t.rows, cols=t.cols, cell=t.cell_px(), tilt=t.tilt_deg(), error=t.error,
                                bent=t.bend is not None)
            if media.kind != "pictures":
                shot.votes = (int(np.min(t.count)) if np.size(t.count) else 0, VOTES)
                shot.points = t.img_pts
                shot.numbers["detections"] = 100 * t.detections / max(1, t.frames)
        if self.free_path and shot.hits:
            shot.choices = {word: f"{self.overlay.chosen.get(word, 0) % len(found) + 1}/{len(found)}"
                            for word, found in shot.hits.items() if len(found) > 1}
        self.shot = shot
        if not self.waiting:
            self.waiting = True
            self.ready.emit()
