"""New word-search sheets: where the words go, and which letters fill the rest. No windows here
(sheet_print.py draws the paper)."""
import random

from ar_wordsearch import arabic
from ar_wordsearch.search import DIRS, find_all, search_free_paths

SIZES = range(8, 17)
# which of the 8 directions a level uses: DIRS is right, down, left, up, then the diagonals
RIGHT, DOWN, LEFT, UP, *DIAGONALS = DIRS
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

THEMES = {
    # only letters that look the same in the word and on the sheet (no ة أ ى ء: arabic.clean changes them)
    "ar": {"vision": "كاميرا بكسل مرشح روبوت تتبع ضجيج تصوير حدود شبكات تباين سطوع ظلال".split(),
           "syria": "دمشق حلب حمص طرطوس تدمر درعا معلولا صافيتا يبرود بانياس منبج عفرين".split(),
           "nature": "نهر جبل غيوم ورود شجر بحر نجوم قمر مطر زيتون ياسمين صنوبر".split(),
           "science": "كوكب مجهر تفاعل برهان مغناطيس مختبر حاسوب منطق معادن غازات مجسم تلسكوب".split()},
    "en": {"vision": "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT LENS SHADOW BLUR".split(),
           "space": "PLANET ORBIT COMET GALAXY ROCKET SATURN MOON ECLIPSE NEBULA STAR GRAVITY METEOR".split(),
           "nature": "RIVER FOREST MOUNTAIN OCEAN FLOWER CLOUD THUNDER ISLAND DESERT VALLEY RAIN LEAF".split(),
           "coding": "PYTHON ARRAY LOOP STRING CLASS FUNCTION VARIABLE COMPILER POINTER STACK QUEUE DEBUG".split()},
}


def directions(level, right_to_left):
    """easy: along the reading direction and down. medium: also the diagonals that go down.
    hard: all 8."""
    along = LEFT if right_to_left else RIGHT
    if level == "easy":
        return [along, DOWN]
    if level == "medium":
        return [along, DOWN] + [d for d in DIAGONALS if d[0] > 0]
    return list(DIRS)


class NoRoom(ValueError):
    """The words do not fit on a sheet of this size."""


class Sheet:
    """letters: rows of letters. words: the list to print, with the decoy. places: {word: path}."""

    def __init__(self, letters, words, places, decoys, title=""):
        self.letters, self.words, self.places, self.decoys, self.title = letters, words, places, decoys, title
        self.size = len(letters)
        self.arabic = arabic.is_arabic(words)

    def cells(self):
        """The letters as the search wants them: three candidates per cell."""
        return [[[(letter, 1.0)] * 3 for letter in row] for row in self.letters]


def make(words, size, level="medium", decoys=(), winding=False, seed=None, title=""):
    """A Sheet with all words at random places. decoys: words for the list that are certainly not
    on the sheet. winding: the words turn from neighbour to neighbour (B2). Raises NoRoom."""
    random_ = random.Random(seed)
    words = [clean(w) for w in words]
    words = [w for w in dict.fromkeys(words) if w]
    decoys = [w for w in dict.fromkeys(clean(w) for w in decoys) if w and w not in words]
    if not words or max(map(len, words)) > (size if not winding else size * 2):
        raise NoRoom
    rtl = arabic.is_arabic(words)
    allowed, alphabet = directions(level, rtl), arabic.ALPHABET if rtl else list(LETTERS)
    for _ in range(60):
        grid = _plant(words, size, allowed, winding, random_)
        if grid is None:
            continue
        grid, places = grid
        for _ in range(20):                                # other filling letters, until it is fair
            letters = [[ch or random_.choice(alphabet) for ch in row] for row in grid]
            sheet = Sheet(["".join(row) for row in letters], words + decoys, places, decoys, title)
            if _fair(sheet, winding):
                random_.shuffle(sheet.words)
                return sheet
    raise NoRoom


def clean(word):
    """Only letters that a sheet can show, like search.load_words does it."""
    word = arabic.clean(word.strip().upper())
    return "".join(ch for ch in word if ch in LETTERS or ch in arabic.ALPHABET)


def _plant(words, size, allowed, winding, random_):
    """(grid with None in the free cells, places), or None when a word found no room."""
    grid, places = [[None] * size for _ in range(size)], {}
    for word in sorted(words, key=len, reverse=True):      # the long ones are the hard ones to place
        for _ in range(400):
            start = random_.randrange(size), random_.randrange(size)
            path = _wind(start, len(word), size, random_) if winding else _straight(
                start, random_.choice(allowed), len(word), size)
            if path and all(grid[r][c] in (None, ch) for (r, c), ch in zip(path, word)):
                break
        else:
            return None
        places[word] = path
        for (r, c), ch in zip(path, word):
            grid[r][c] = ch
    return grid, places


def _straight(start, step, length, size):
    r, c = start[0] + step[0] * (length - 1), start[1] + step[1] * (length - 1)
    if not (0 <= r < size and 0 <= c < size):
        return None
    return [(start[0] + i * step[0], start[1] + i * step[1]) for i in range(length)]


def _wind(start, length, size, random_):
    """A path that prefers to go on in its direction, but turns now and then."""
    path, step = [start], random_.choice(DIRS)
    while len(path) < length:
        options = [step] * 3 + random_.sample(DIRS, 8)
        for dr, dc in options:
            cell = path[-1][0] + dr, path[-1][1] + dc
            if 0 <= cell[0] < size and 0 <= cell[1] < size and cell not in path:
                path.append(cell)
                step = dr, dc
                break
        else:
            return None
    return path


def _fair(sheet, winding):
    """Every word stands on the sheet exactly once, the decoys not at all."""
    cells = sheet.cells()
    if winding:
        found = search_free_paths(cells, sheet.words)
        return all(bool(found[w]) != (w in sheet.decoys) for w in sheet.words)
    return all(len(find_all(w, cells)) == (w not in sheet.decoys) for w in sheet.words)
