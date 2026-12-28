"""What all pages share: the settings, the word list and the engine."""
import json
import os
import tempfile
from contextlib import suppress

from PySide6.QtCore import QObject, QSettings, Signal

from ar_wordsearch import arabic
from ar_wordsearch.search import load_words

from . import texts, theme
from .engine import HERE, Engine
from .examples import Shelf

DEFAULTS = dict(language="ar", theme="light", sound=True, mirror=False, camera=0, words="examples/words.txt",
                free_path=False, best={})


def shown_path(path):
    """Short form of a path: from the project folder on, if the file lies there."""
    path = os.path.abspath(path)
    inside = os.path.normcase(path).startswith(os.path.normcase(HERE + os.sep))
    return (os.path.relpath(path, HERE) if inside else path).replace("\\", "/")


class Settings:
    """The values that stay when the application is closed. store: a QSettings."""

    def __init__(self, store=None):
        self.store = store or QSettings(QSettings.IniFormat, QSettings.UserScope, "AR Word Search", "Studio")

    def __getitem__(self, name):
        try:
            return json.loads(self.store.value(name, ""))
        except (TypeError, ValueError):
            return DEFAULTS[name]

    def __setitem__(self, name, value):
        self.store.setValue(name, json.dumps(value, ensure_ascii=False))


class Session(QObject):
    words_changed = Signal()

    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or Settings()
        texts.use(self.settings["language"])
        theme.use(self.settings["theme"])
        self.free_path = bool(self.settings["free_path"])
        self.words, self.words_path = [], ""
        self.engine, self.shelf = Engine(), Shelf()
        self.folder = tempfile.TemporaryDirectory(prefix="word_hunter_")       # only for this run: two windows can be open
        self.engine.set("mirror", self.settings["mirror"])
        self.load_words(os.path.join(HERE, self.settings["words"]))

    def close(self):
        """End the threads and remove the files of this run."""
        self.shelf.stop()
        self.engine.stop()
        with suppress(OSError):
            self.folder.cleanup()

    # ---------- the word list ----------
    def load_words(self, path, free_path=None):
        """False when the file has no words."""
        try:
            words = load_words(path)
        except (OSError, UnicodeDecodeError):
            words = []
        if not words or not one_language(words):
            return False
        self.set_words(words, path, free_path)
        self.settings["words"] = path
        return True

    @property
    def word_list(self):
        """What set_words needs to bring the present list back."""
        return list(self.words), self.words_path, self.free_path

    def set_words(self, words, path="", free_path=None):
        """path: the file they come from, empty when they were typed."""
        if free_path is not None:
            self.free_path = free_path
            self.settings["free_path"] = free_path
        self.words, self.words_path = list(words), path
        self.engine.set_words(self.words, self.free_path)
        self.words_changed.emit()

    def words_beside(self, path):
        """A word list that lies next to a picture: sheet.txt for sheet.png, else words.txt."""
        folder, name = os.path.split(os.path.abspath(path))
        stem = os.path.splitext(name)[0]
        for candidate in (stem + ".txt", "words_" + stem + ".txt", "words.txt"):
            file = os.path.join(folder, candidate)
            if os.path.isfile(file) and os.path.normcase(file) != os.path.normcase(os.path.abspath(self.words_path)):
                return file
        return None

    # ---------- the game ----------
    def best_time(self, key, seconds=None):
        """The best time for a kind of game; seconds: a new result. Returns (best, is it new?)."""
        best = self.settings["best"]
        old = best.get(key)
        if seconds is None:
            return old, False
        if old is not None and old <= seconds:
            return old, False
        best[key] = round(seconds, 1)
        self.settings["best"] = best
        return seconds, True


def one_language(words):
    """One reader reads the whole sheet, so a list must not mix the alphabets."""
    return len({arabic.is_arabic(w) for w in words}) == 1
