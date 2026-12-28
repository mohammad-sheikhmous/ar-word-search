"""Settings: language, look, sounds, camera; the keys; what this application is."""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QGridLayout, QWidget

from .. import sounds, texts, theme
from ..opening import SIDES
from ..texts import tr
from ..widgets import Key, Painted, Segments, card, column, label, plain, right_to_left, row, span

KEYS = [(("Ctrl", "\u200e1…6"), "pages"), (("Space",), "space"), (("←", "→"), "arrows"), (("S",), "s"), (("I",), "i"),
        (("N",), "n"), (("R",), "r"), (("F",), "f"), (("Esc",), "esc")]
OPTIONS = 640                                # px: width of the options


def option(name, control, note=""):
    """A white block: what can be chosen at the start, the choice at the end."""
    words = column(None, label(tr(name), "head"), *([label(tr(note), "small")] if note else []), None, gap=0)
    out = card(row(words, None, control, margins=(20, 0, 14, 0) if texts.language() == "en" else (14, 0, 20, 0)))
    out.setFixedHeight(72)
    return out


class SettingsPage(Painted, QWidget):
    def __init__(self, window):
        super().__init__()
        self.window_, self.settings = window, window.session.settings
        sounds.enabled = self.settings["sound"]

        def choice(options, value, on):
            return Segments(options, value, 42, on, "panel", size=15)
        yes_no = [("on", tr("set.on"), ""), ("off", tr("set.off"), "")]
        self.mirror = choice(yes_no, "on" if self.settings["mirror"] else "off", lambda v: self.set_mirror(v == "on"))
        options = column(
            option("set.language", choice([("ar", "العربية", ""), ("en", "English", "")], texts.language(), self.set_language)),
            option("set.look", choice([("light", tr("set.light"), "sun"), ("dark", tr("set.dark"), "moon")],
                                      "dark" if theme.is_dark() else "light", self.set_look)),
            option("set.sound", choice(yes_no, "on" if self.settings["sound"] else "off", lambda v: self.set_sound(v == "on"))),
            option("set.camera", choice([(n, n, "") for n in "0123"], str(self.settings["camera"]), self.set_camera),
                   "set.camera_text"),
            option("set.mirror", self.mirror, "set.mirror_text"))
        keys = QGridLayout()
        keys.setHorizontalSpacing(16)
        keys.setVerticalSpacing(7)
        keys.setColumnStretch(1, 1)
        for i, (caps, text) in enumerate(KEYS):
            line = plain(row(*(Key(cap) for cap in caps), gap=3))
            line.setLayoutDirection(Qt.LeftToRight)                    # Ctrl is on the left of every keyboard
            keys.addWidget(line, i, 0, Qt.AlignLeft)
            keys.addWidget(self._on_desk(label(tr("key." + text)), 15), i, 1)
        about = self._on_desk(label(tr("set.about_text"), wrap=True), 14)
        help_ = plain(column(keys, None, about, gap=14))
        self.columns = row(plain(options, OPTIONS), help_, gap=52)
        self.columns.setStretch(1, 1)
        self.setLayout(column(None, self.columns, margins=(SIDES, 0, SIDES, SIDES)))

    @staticmethod
    def _on_desk(text, size):
        text.setStyleSheet(f"color: {theme.color('on_desk').name()}; font-size: {size}px;")
        return text

    def paint(self, p):
        """The name of the page, in the room above the blocks: as wide as the options, or on a large
        screen as wide as the page."""
        name, page, high = tr("nav.settings"), self.width() - 2 * SIDES, self.columns.geometry().top() - 24 - 18
        ink = theme.outline(name)[1]
        large = high * ink.width() / ink.height() > .8 * page
        theme.title(p, span(self, SIDES, page if large else OPTIONS, 24, high), name, "hue" if theme.is_dark() else "on_desk",
                    right_to_left(self))

    def set_language(self, value):
        self.settings["language"] = value
        QTimer.singleShot(190, lambda: self.window_.rebuild(language=value))         # after the block has moved

    def set_look(self, value):
        self.settings["theme"] = value
        QTimer.singleShot(190, lambda: self.window_.rebuild(look=value))

    def set_camera(self, number):
        self.settings["camera"] = int(number)

    def set_sound(self, on):
        self.settings["sound"] = sounds.enabled = on

    def set_mirror(self, on):
        self.settings["mirror"] = on
        self.window_.session.engine.set("mirror", on)
        self.window_.pages["solve"].mirror.setChecked(on)
