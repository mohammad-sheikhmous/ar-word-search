"""The main window: the pages, the way between them, messages, keys and dropped files."""
import os

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSize, Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow, QStackedWidget, QWidget

from . import texts, theme
from .media import Media, kind_of
from .texts import tr
from .theme import EDGE
from .widgets import Button, Painted, Toast, column, dashes, mix, right_to_left, row, slide, span

PAGES = ("home", "solve", "play", "lab", "make", "settings")


class Nav(Painted, QWidget):
    """The logo leads home, the words to the pages. A solid block stands behind the present one."""
    LOGO, PAD, GAP = 38, 16, 2

    def __init__(self, go):
        super().__init__()
        self.go, self.value, self.over = go, "", None
        self.names = PAGES[1:5]
        self.widths = [theme.advance(tr("nav." + n), 16, 600) + 2 * self.PAD for n in self.names]
        self.setFixedSize(round(self.LOGO + 14 + sum(self.widths) + self.GAP * len(self.names)), Header.HEIGHT)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("nav.home"))

    def _areas(self):
        """{name: area}"""
        out, x = {"home": span(self, 0, self.LOGO, (self.height() - self.LOGO) / 2, self.LOGO)}, self.LOGO + 14.0
        for name, width in zip(self.names, self.widths):
            out[name] = span(self, x, width, 10, self.height() - 20)
            x += width + self.GAP
        return out

    def set_value(self, name):
        self.value = name
        self.update()

    def _at(self, pos):
        return next((n for n, area in self._areas().items() if area.contains(pos)), None)

    def mouseMoveEvent(self, event):
        self.over = self._at(event.position())
        self.setToolTip(tr("nav.home") if self.over == "home" else "")
        self.update()

    def leaveEvent(self, _):
        self.over = None
        self.update()

    def mouseReleaseEvent(self, event):
        name = self._at(event.position())
        if name:
            self.go(name)

    def paint(self, p):
        areas = self._areas()
        home = areas["home"]
        theme.logo(p, home.x(), home.y(), home.width(), "on_desk", "hue" if theme.is_dark() else
                   mix(theme.WHITE, "hue", .35 * (self.over == "home")))
        if self.over in self.names and self.over != self.value:
            theme.block(p, areas[self.over], "desk_cell")
        if self.value in self.names:
            theme.block(p, areas[self.value], "mark")
        for name in self.names:
            theme.write(p, areas[name], tr("nav." + name), 16, "on_mark" if name == self.value else "on_desk", 600,
                        align=Qt.AlignHCenter)


class Header(QWidget):
    """The upper edge of every page but the cover. After the words comes room for the tools of the page."""
    HEIGHT = 56

    def __init__(self, go, pages):
        super().__init__()
        self.setFixedHeight(self.HEIGHT)
        self.nav, self.tools = Nav(go), QStackedWidget()
        self.places = {name: self.tools.addWidget(getattr(page, "tools", None) or QWidget()) for name, page in pages.items()
                       if name != "home"}
        self.gear = Button("", "gear", "desk", tr("nav.settings"), lambda: go("settings"), 36)
        self.setLayout(row(self.nav, 10, self.tools, self.gear, gap=6, margins=(EDGE + 2, 0, EDGE + 2, 0)))
        self.layout().setStretch(2, 1)

    def set_value(self, name):
        self.setVisible(name != "home")
        if name != "home":
            self.nav.set_value(name)
            self.tools.setCurrentIndex(self.places[name])
            self.gear.held = name == "settings"
            self.gear.update()


class Wipe(Painted, QWidget):
    """From one page to the next: the highlighter of the new page runs over the old one, and the new
    page appears on its colour."""
    TIME = 430

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.old = self.new = self.running = None
        self.hide()

    def start(self, old, new, hue, y):
        self.old, self.new, self.hue, self.y, self.t = old, new, hue, y, 0.0
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.running = slide(self, self._move, 0.0, 1.0, self.TIME, QEasingCurve.Linear)
        self.running.finished.connect(self.stop)

    def _move(self, t):
        self.t = t
        self.update()

    def stop(self):
        running, self.running = self.running, None
        if running is not None:
            running.stop()
        self.old = self.new = None
        self.hide()

    def paint(self, p):
        if self.old is None:
            return
        w, h = self.width(), self.height()
        run = min(1.0, self.t / .62)
        run = run * run * (3 - 2 * run)
        if run < 1:
            p.drawPixmap(0, 0, self.old)
        high = 70 + (2.6 * h + 2 * abs(self.y - h / 2) - 70) * run ** 2.2        # the stroke gets as high as the window
        length = (w + high) * run
        x = w + high / 2 - length if right_to_left(self) else -high / 2
        theme.stroke(p, QRectF(x, self.y - high / 2, max(length, high), high), self.hue)
        show = max(0.0, (self.t - .5) / .5)
        if show:
            p.setOpacity(1 - (1 - show) ** 2)
            p.drawPixmap(0, 0, self.new)


class DropHere(Painted, QWidget):
    """Shown while a file is held over the window."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()

    def show_over(self):
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()

    def paint(self, p):
        area, middle = QRectF(self.rect()), Qt.AlignHCenter
        p.fillRect(area, theme.color(theme.BLACK, .88))
        dashes(p, area.adjusted(28, 28, -28, -28), "hue", 5)
        theme.icon(p, "download", area.center() - QPointF(0, 70), 84, "hue")
        line = QRectF(0, area.center().y(), area.width(), 80)
        theme.write(p, line, tr("drop.here"), 34, theme.WHITE, 700, align=middle)
        theme.write(p, line.adjusted(0, 62, 0, 22), tr("drop.kinds"), 17, theme.FAINT, 400, align=middle)


class Window(QMainWindow):
    def __init__(self, session):
        super().__init__()
        self.session, self.pages, self.current, self.full = session, {}, None, False
        self.setAcceptDrops(True)
        self.setMinimumSize(QSize(1200, 620))
        self.build()
        self.go("home")
        engine = session.engine
        engine.ready.connect(self.show_shot)
        engine.problem.connect(lambda name: self.toast(tr("msg." + name), "warn"))
        engine.saved.connect(lambda path, small: self.toast(tr("msg.saved", path=_short(path)), picture=small,
                                                            on=lambda: open_folder(path)))
        engine.frozen.connect(self.inspect)
        engine.start()
        session.shelf.start(QThread.LowPriority)

    # ---------- building ----------
    def build(self):
        """Create all pages. Also after a change of the language or the colours: that is simpler and
        safer than changing every text in place."""
        from .pages.home import HomePage
        from .pages.lab import LabPage
        from .pages.make import MakePage
        from .pages.play import PlayPage
        from .pages.settings import SettingsPage
        from .pages.solve import SolvePage
        app = QApplication.instance()
        app.setLayoutDirection(Qt.RightToLeft if texts.language() == "ar" else Qt.LeftToRight)
        app.setStyleSheet(theme.style_sheet())
        self.setWindowTitle(tr("app.name"))
        self.setWindowIcon(app_icon())
        for page in self.pages.values():
            if hasattr(page, "close_page"):
                page.close_page()
        before = self.pages
        self.pages = {name: page(self) for name, page in (
            ("home", HomePage), ("solve", SolvePage), ("play", PlayPage), ("lab", LabPage), ("make", MakePage),
            ("settings", SettingsPage))}
        for name, page in before.items():
            if hasattr(page, "hand_over"):
                page.hand_over(self.pages[name])
        self.stack = QStackedWidget()
        for page in self.pages.values():
            self.stack.addWidget(page)
        self.header = Header(self.go, self.pages)
        self.desk = Desk()
        self.desk.setLayout(column(self.header, self.stack, gap=0))
        self.setCentralWidget(self.desk)
        self.message, self.wipe, self.drop = Toast(self.desk, self.message_end), Wipe(self.desk), DropHere(self.desk)
        self.message.shown.connect(lambda on: self._tell("hush", on))
        theme.dark_title_bar(self)

    def rebuild(self, language=None, look=None):
        """New language or colours: the same page again. What was open stays open."""
        page, old = self.current, self.desk.grab()               # first the picture, still in the old colours
        self._tell("leave")
        if language:
            texts.use(language)
        if look:
            theme.use(look)
        self.session.engine.close_source()
        self.current = None
        self.build()
        self.go(page, old=old)

    # ---------- between the pages ----------
    def go(self, name, source=None, old=None):
        """source: the widget that was clicked, the stroke of the highlighter starts at its height."""
        if self.full:
            self.toggle_full()
        if name == self.current:
            return
        self.message.hide()
        if self.current:
            if self.isVisible():
                old = self.desk.grab()                       # also in the middle of the last change
            self._tell("leave")
        self.wipe.stop()
        self.current = name
        theme.enter(name)
        self.header.set_value(name)
        self.stack.setCurrentWidget(self.pages[name])
        self.setFocus()                                          # the keys belong to the page, not to its first button
        self._tell("enter")
        self.desk.update()
        if old is not None:
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest.value)       # everything is in its place now
            y = source.mapTo(self.desk, source.rect().center()).y() if source else self.header.height() / 2
            self.wipe.start(old, self.desk.grab(), theme.page_hue(name), y)

    def message_end(self, width):
        """Where a message of this width ends, in px from the side where a line starts: before the tools of
        the page (its list `fixed`), if there is room between them and the words of the navigation; else over
        the tools."""
        rtl, whole = right_to_left(self.desk), self.desk.width()

        def start(widget):
            x = widget.mapTo(self.desk, QPoint(0, 0)).x()
            return whole - x - widget.width() if rtl else x
        header, tools = self.header, [w for w in getattr(self.pages.get(self.current), "fixed", ()) if w.isVisible()]
        end = min([start(w) for w in tools] or [start(header.gear)]) - 10
        fits = header.isVisible() and end - start(header.nav) - header.nav.width() - 12 >= width
        return end if fits else whole - 60

    def _tell(self, what, *args):
        function = getattr(self.pages.get(self.current), what, None)
        if function:
            function(*args)

    def toast(self, text, icon="info", **more):
        self.message.show_text(text, icon, **more)

    def show_shot(self):
        shot = self.session.engine.take()
        page = self.pages[self.current]
        if shot is not None and hasattr(page, "show_shot"):
            page.show_shot(shot)

    def open(self, path, **options):
        """Open a picture, a video or a camera under Solve."""
        self.go("solve")
        self.pages["solve"].open(path, **options)

    def open_example(self, example):
        self.go("solve")
        self.pages["solve"].open_example(example)

    def inspect(self, frozen):
        """A picture for the pipeline viewer: dict(frame, name, live), see Engine.freeze."""
        self.go("lab")
        self.pages["lab"].inspect(frozen)

    def play_current(self):
        """Play on the sheet that is open under Solve. A camera stays live. Of a video the present
        frame is taken: a film that ends is no good place for a game."""
        solve, shot = self.pages["solve"], self.pages["solve"].shot
        if shot is None:
            self.toast(tr("msg.nothing_open"))
            return
        path, frame = solve.path, None
        if solve.kind == "video":
            media = Media(path)
            media.seek(shot.position)
            frame = media.read()
            media.close()
        elif solve.kind == "pictures" and os.path.isdir(path):
            path = Media(path).files[shot.position]
        if frame is None:
            self.new_game().load(path)
        else:
            places = {word: [cells for cells, _ in hits] for word, hits in shot.hits.items() if hits}
            self.new_game().load_frame(frame, places)

    def new_game(self):
        """The game page, without its older game."""
        self.pages["play"].path = ""
        self.go("play")
        return self.pages["play"]

    # ---------- keys, dropped files, size ----------
    def keyPressEvent(self, event):
        """Keys of the present page. The code of the key itself is used, not its letter: the same key
        gives another letter while the keyboard is set to Arabic."""
        page, key = self.pages[self.current], event.key()
        letter = event.nativeVirtualKey() if 0x41 <= event.nativeVirtualKey() <= 0x5A else key
        if key == Qt.Key_Escape and self.full or key == Qt.Key_F11 or letter == Qt.Key_F:
            self.toggle_full()
        elif key == Qt.Key_Escape:
            self.go("home")
        elif event.modifiers() & Qt.ControlModifier and Qt.Key_1 <= key < Qt.Key_1 + len(PAGES):
            self.go(PAGES[key - Qt.Key_1])
        elif key == Qt.Key_Space and hasattr(page, "toggle"):
            page.toggle()
        elif key in (Qt.Key_Left, Qt.Key_Right) and hasattr(page, "step"):
            page.step(1 if key == Qt.Key_Right else -1)
        elif self.current == "solve" and page.shot and letter in (Qt.Key_S, Qt.Key_I, Qt.Key_N, Qt.Key_R):
            {Qt.Key_S: page.snapshot, Qt.Key_I: page.examine, Qt.Key_N: self.session.engine.next_path,
             Qt.Key_R: page.restart}[letter]()
        else:
            super().keyPressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.drop.show_over()

    def dragLeaveEvent(self, _):
        self.drop.hide()

    def dropEvent(self, event):
        self.drop.hide()
        path = event.mimeData().urls()[0].toLocalFile()
        kind = kind_of(path) if path else None
        if kind is None:
            self.toast(tr("msg.unknown_file"), "warn")
        elif kind == "words":
            if not self.session.load_words(path):
                self.toast(tr("msg.words_failed"), "warn")
        elif self.current == "lab" and kind == "pictures" and os.path.isfile(path):
            self.pages["lab"].open_picture(path)
        elif self.current == "play" and kind == "pictures" and os.path.isfile(path):
            self.pages["play"].load_file(path)
        else:
            self.open(path)

    def toggle_full(self):
        """Only the picture on the whole screen, for showing it to others."""
        page = self.pages[self.current]
        if not hasattr(page, "set_full"):
            return
        self.full = not self.full
        self.setFocus()                          # the keys belong to the page, not to its first button
        self.header.setVisible(not self.full)
        page.set_full(self.full)
        if self.full:
            self.before_full = self.isMaximized()
            self.showFullScreen()
        elif self.before_full:
            self.showMaximized()
        else:
            self.showNormal()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.message.place()
        self.wipe.hide()

    def closeEvent(self, event):
        self.hide()                                  # the threads finish behind a window that has already gone
        for page in self.pages.values():
            if hasattr(page, "close_page"):
                page.close_page()
        self.session.close()
        super().closeEvent(event)


def _short(path):
    from .session import shown_path
    return shown_path(path)


def open_folder(path):
    """Show the folder of a file in the file manager."""
    QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))


def app_icon():
    """The logo on its yellow block, in the sizes that Windows asks for."""
    out = QIcon()
    for size in (16, 24, 32, 48, 64, 256):
        picture = QPixmap(size, size)
        picture.fill(Qt.transparent)
        p = QPainter(picture)
        p.setRenderHint(QPainter.Antialiasing)
        theme.block(p, QRectF(0, 0, size, size), theme.HUES["home"], .16 * size)
        theme.logo(p, .13 * size, .13 * size, .74 * size, theme.BLACK, theme.WHITE)
        p.end()
        out.addPixmap(picture)
    return out


class Desk(Painted, QWidget):
    """What lies under all blocks: the colour of the page."""

    def paint(self, p):
        p.fillRect(self.rect(), theme.color("desk"))
