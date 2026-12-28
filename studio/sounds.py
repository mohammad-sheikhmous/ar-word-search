"""Short sounds of the game. They are computed once and kept as small files in the temporary folder;
winsound is part of Python on Windows, elsewhere the game is silent."""
import os
import tempfile
import wave

import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

RATE = 22050
# name: (frequency in Hz, start and length in seconds) of its notes
NOTES = {
    "found": [(660, 0, .12), (880, .09, .2)],
    "wrong": [(196, 0, .16), (165, .1, .2)],
    "machine": [(440, 0, .1), (330, .1, .18)],
    "hint": [(740, 0, .22)],
    "won": [(523, 0, .16), (659, .13, .16), (784, .26, .16), (1047, .39, .42)],
    "lost": [(392, 0, .2), (330, .18, .2), (262, .36, .4)],
}
enabled = True


def _file(name):
    path = os.path.join(tempfile.gettempdir(), f"word_hunter_{name}.wav")
    if not os.path.isfile(path):
        notes = NOTES[name]
        out = np.zeros(int(RATE * (max(s + n for _, s, n in notes) + .05)))
        for frequency, start, length in notes:
            t = np.arange(int(RATE * length)) / RATE
            tone = np.sin(2 * np.pi * frequency * t) + .3 * np.sin(4 * np.pi * frequency * t)
            shape = np.minimum(1, t / .008) * np.exp(-5 * t / length)         # soft start, slow end
            first = int(RATE * start)
            out[first:first + len(t)] += tone * shape
        data = np.int16(out / np.abs(out).max() * .35 * 32767)
        with wave.open(path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
    return path


def play(name):
    if enabled and winsound:
        try:
            winsound.PlaySound(_file(name), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except (OSError, RuntimeError):
            pass                                  # no sound card, or no place for the file
