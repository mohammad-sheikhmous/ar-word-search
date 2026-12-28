"""The examples on the opening pages and in the menus. Only those whose files exist are shown."""
import os
from dataclasses import dataclass

import cv2 as cv
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .engine import CLOSING, HERE
from .media import TRIAL, Media, kind_of
from .stage import to_image

SHEETS, PHOTOS, OTHER, VIDEOS = ("examples/Arabic Examples/", "examples/Low-light Examples/",
                                 "examples/Other Tests/test_images/", "examples/Videos/")


@dataclass(frozen=True)
class Example:
    name: str                       # its text: "example." + name
    source: str
    words: str
    note: str = "picture_note"
    free_path: bool = False
    position: int = 0               # frame of a video at which it starts

    @property
    def path(self):
        """Absolute path of the source, with its "trial:"."""
        trial = self.source.startswith(TRIAL)
        return (TRIAL if trial else "") + os.path.join(HERE, self.source[len(TRIAL):] if trial else self.source)

    @property
    def words_path(self):
        return os.path.join(HERE, self.words)

    def exists(self):
        path = self.path[len(TRIAL):] if self.path.startswith(TRIAL) else self.path
        return os.path.isfile(path) and os.path.isfile(self.words_path)


EXAMPLES = [
    Example("trial_ar", TRIAL + SHEETS + "arabic_16.png", SHEETS + "arabic_16.txt", "trial_note"),
    Example("trial_en", TRIAL + "examples/example_1.png", "examples/words.txt", "trial_note"),
    Example("photo_en", "examples/example_2.jpg", "examples/words.txt"),
    Example("sheet_ar", SHEETS + "arabic_13.png", SHEETS + "arabic_13.txt"),
    Example("shadow", PHOTOS + "3.jpg", "examples/words.txt"),
    Example("turned", PHOTOS + "9.jpg", "examples/words.txt"),
    Example("free", OTHER + "16.jpg", OTHER + "words_16.txt", free_path=True),
    # Recordings of an earlier version (branch zain1): its texts and lines are part of the picture.
    # They start in a part where only the camera picture is seen (clean_frames.json).
    Example("old_en", VIDEOS + "English1.mp4", VIDEOS + "words_english_16.txt", "old_note", position=875),
    Example("old_ar", VIDEOS + "Arabic1.mp4", SHEETS + "arabic_16.txt", "old_note"),
]


def available():
    return [e for e in EXAMPLES if e.exists()]


class Shelf(QThread):
    """The small pictures of the examples: made once, without holding up the window, and kept."""
    done = Signal(str, QImage)                   # name of the example, its picture

    def __init__(self, width=380):
        super().__init__()
        self.width, self.stopping, self.pictures = width, False, {}

    def run(self):
        for example in available():
            if self.stopping:
                return
            try:
                media = Media(example.path)
                if kind_of(example.path) == "trial":
                    media.position = 105                 # a moment in which the sheet is well tilted
                elif example.position:
                    media.seek(example.position)
                frame = media.read()
                media.close()
            except (IOError, cv.error):
                continue
            if frame is not None:
                k = self.width / frame.shape[1]
                self.pictures[example.name] = to_image(cv.resize(frame, None, fx=k, fy=k, interpolation=cv.INTER_AREA))
                self.done.emit(example.name, self.pictures[example.name])

    def stop(self):
        self.stopping = True
        self.wait(CLOSING)
