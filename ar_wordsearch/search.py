"""T3: 8-direction search, tolerant search, orientation (all new code)."""
import cv2 as cv
from . import arabic, letters
from .sheet_reader import decide

DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
TURNS = [None, cv.ROTATE_90_CLOCKWISE, cv.ROTATE_180, cv.ROTATE_90_COUNTERCLOCKWISE]
# Tolerant search: how close the wanted letter must score to the best one. Chosen on near-miss
# words (one letter of a real word changed) after voting on real frames: with a larger margin more
# of them are announced, with a smaller one real words are lost (evaluate/real_video.py).
ENGLISH_MARGIN, ARABIC_MARGIN = 0.01, 0.02
# Share of equal letters above which two readings show the same sheet: on the real
# frames wrong letters agree in up to 9 % of the cells, two frames of the same sheet in 47 % or more.
SAME_SHEET = 0.3
# Letters beyond the third, summed over the exactly found words, that prove the reading direction.
# A word of n letters stands somewhere on a random 16x16 sheet with a probability of about
# 2048 / 26^n, so 3 such letters come by chance once in about 10000 readings. On real frames
# 204 wrong rotations did not show a single word.
PROOF = 3

def load_words(path):
    """One word per line. Upper case, spaces removed, duplicates dropped (first one kept).
    utf-8-sig also accepts files saved with a BOM (Windows Notepad). Arabic words: other
    spellings of a letter (e.g. أ, ة) become one of the 28 grid letters (arabic.clean)."""
    words = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            w = arabic.clean(line.strip().upper().replace(" ", ""))
            if w and w not in words:
                words.append(w)
    return words

def reader(words):
    """The module that reads this word list's sheet: arabic if the words are Arabic (B1)."""
    return arabic if arabic.is_arabic(words) else letters

def substitutable(ch, cands):
    """May this cell count as letter ch in the tolerant search? Yes if it was not read at all
    ('?', e.g. covered by a hand), or if ch itself scored almost as well as the best letter.
    It is not enough that the first TWO candidates are close: on a sheet with RUNTIMX the
    last cell gave X 0.98, K 0.98, E 0.95, and the absent word RUNTIME was announced."""
    best, score = cands[0]
    if best == "?":
        return True
    margin = ARABIC_MARGIN if arabic.is_arabic(best) else ENGLISH_MARGIN
    return any(letter == ch and score - other <= margin + 1e-6 for letter, other in cands[1:])

def find_all(word, cells, max_subs=0):
    """Every place the word appears, as a list of (cells, substitutions), best first.
    A palindrome read backwards covers the same cells: it is counted once."""
    rows, cols, n = len(cells), len(cells[0]), len(word)
    hits, seen = [], set()

    def cost(ch, cand):
        """0: the cell shows ch. 1: it may count as ch. Else too much for any path."""
        if cand[0][0] == ch:
            return 0
        return 1 if max_subs and substitutable(ch, cand) else max_subs + 1

    for r in range(rows):
        for c in range(cols):
            first = cost(word[0], cells[r][c])
            if first > max_subs:
                continue                           # nearly all cells: no direction can start here
            for dr, dc in DIRS:
                if not (0 <= r + dr * (n - 1) < rows and 0 <= c + dc * (n - 1) < cols):
                    continue
                subs = first
                for i in range(1, n):
                    subs += cost(word[i], cells[r + dr * i][c + dc * i])
                    if subs > max_subs:
                        break
                if subs > max_subs:
                    continue
                path = [(r + dr * i, c + dc * i) for i in range(n)]
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    hits.append((path, subs))
    return sorted(hits, key=lambda h: h[1])        # stable: exact matches first

def find(word, cells, max_subs=0):
    """Best match as (cells, substitutions), or None."""
    hits = find_all(word, cells, max_subs)
    return hits[0] if hits else None

def search_every(cells, words):
    """{word: list of hits}. Exact search first; only the words still missing get the
    tolerant search, so a word found exactly is never changed or lost by it."""
    hits = {w: find_all(w, cells) for w in words}
    for w in words:
        if not hits[w]:
            hits[w] = find_all(w, cells, min(2, len(w) // 3))
    return hits

def search_all(cells, words):
    """{word: best hit (cells, substitutions) or None}."""
    return {w: (h[0] if h else None) for w, h in search_every(cells, words).items()}


def search_free_paths(cells, words):
    """B2 search over eight-neighbour paths, returned in the standard hit format.

    Free-path matches are exact top-candidate matches and carry zero substitutions;
    the standard overlay can therefore project them with the same interface as T3 hits.
    """
    from .free_path import find_all_paths
    return {word: [(path, 0) for path in paths]
            for word, paths in find_all_paths(cells, words).items()}

def describe(hits):
    """Text for one word: 'found', 'found 2 times', 'found with doubt' or 'not found'."""
    if not hits:
        return "not found"
    text = "found with doubt" if hits[0][1] else "found"
    return text + (f" ({len(hits)} times)" if len(hits) > 1 else "")

def rotate(img, turn):
    """The picture turned clockwise by `turn` quarter turns."""
    return img if turn == 0 else cv.rotate(img, TURNS[turn])       # [L1 · cell 24]

def same_letters(cells, matrix):
    """Share of the read cells that show the letter of `matrix`; 0 for no or another size."""
    if not matrix or (len(cells), len(cells[0])) != (len(matrix), len(matrix[0])):
        return 0.0
    pairs = [(cell[0][0], letter) for row, line in zip(cells, matrix) for cell, letter in zip(row, line)]
    read = [a == b for a, b in pairs if a != "?"]
    return sum(read) / max(len(read), 1)

def search_sheet(cells, words, free_path=False):
    """{word: list of hits, best first}: straight words, or bent ones (B2)."""
    return (search_free_paths if free_path else search_every)(cells, words)

def right_way_up(hits, free_path=False):
    """Do the exactly found words prove that the letters were read in the right direction?"""
    exact = [word for word, found in hits.items() if found and found[0][1] == 0]
    if len(exact) >= max(2, len(hits) / 2):
        return True
    # a bent word has far more places to appear by chance: there only half of the words count
    return not free_path and sum(max(0, len(word) - 3) for word in exact) >= PROOF

def read_upright(warped, words, known=None, free_path=False, log=None):
    """Read a sheet that may be turned by 0, 90, 180 or 270 degrees.
    Returns (turn, scores, pictures, cells, hits) of the rotation that shows most words. The
    others are not read when one is clearly right: its words prove it, or it shows the letters
    of the last sheet (`known` matrix). log: a list that gets (turn, words found exactly, mean
    score, sure) of every rotation that was read."""
    module = reader(words)
    best = None
    for k in module.turns(warped):
        scores, pictures = module.read_sheet(rotate(warped, k))
        cells = decide(scores, pictures, module.ALPHABET)
        hits = search_sheet(cells, words, free_path)
        confidence = sum(c[0][1] for row in cells for c in row) / (len(cells) * len(cells[0]))
        count = sum(bool(h) and h[0][1] == 0 for h in hits.values())
        sure = right_way_up(hits, free_path) or same_letters(cells, known) >= SAME_SHEET
        if log is not None:
            log.append((k, count, confidence, sure))
        if best is None or sure or (count, confidence) > best[0]:
            best = (count, confidence), (k, scores, pictures, cells, hits)
        if sure:
            break
    return best[1]

def solve(warped, words):
    """One picture: (turn, cells, {word: best hit or None})."""
    turn, _, _, cells, hits = read_upright(warped, words)
    return turn, cells, {w: (h[0] if h else None) for w, h in hits.items()}

def unrotate(r, c, turn, rows, cols):
    """Cell in the rotated matrix -> cell in the detected grid (rows x cols)."""
    if turn == 1:
        return rows - 1 - c, r
    if turn == 2:
        return rows - 1 - r, cols - 1 - c
    if turn == 3:
        return c, cols - 1 - r
    return r, c
