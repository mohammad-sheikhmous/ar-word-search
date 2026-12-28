"""The rules of the game: which words are claimed, by whom, and what they are worth. No windows here.

The program has solved the sheet before the game starts, so it can judge every try of the player.
Three ways to play:
  time      find all words, as fast as possible
  machine   the machine claims a word every few seconds; who gets more?
  calm      no clock, hints cost nothing
"""
import math
import time

PACE = {"easy": 28.0, "medium": 16.0, "hard": 8.0}        # seconds the machine needs for a word
LETTER, STREAK, ABSENT = 10, 0.25, 40                     # points per letter; more for a streak; decoys
HINT, MISS = 15, 5                                        # what a hint and a wrong line cost
PAR = 14.0                                                # seconds per word for the third star
PLAYER, MACHINE, NOBODY = "player", "machine", "nobody"


class Game:
    """places: {word: [path]}, every place where a word stands. claims: {word: (who, path)}; the path
    is None for a word that is not on the sheet. clock: gives seconds (tests use their own)."""

    def __init__(self, words, places, mode="time", level="medium", clock=time.monotonic):
        self.words, self.mode, self.pace, self.clock = list(words), mode, PACE[level], clock
        self.places = {w: list(places.get(w, [])) for w in words}
        self.claims, self.hinted, self.wrong = {}, set(), set()
        self.score = self.streak = self.best_streak = self.misses = self.hints = 0
        self.seconds, self.since, self.next_word = 0.0, None, self.pace
        self.gave_up = False

    # ---------- the clock ----------
    @property
    def elapsed(self):
        return self.seconds + (self.clock() - self.since if self.since is not None else 0)

    @property
    def running(self):
        return self.since is not None

    def start(self):
        if not self.running and not self.over:
            self.since = self.clock()

    def pause(self):
        """Also used while the paper is out of the picture: nobody can search then."""
        self.seconds, self.since = self.elapsed, None

    # ---------- the player ----------
    def find(self, path):
        """The player marked these cells. ("found", word), ("again", word) or ("wrong", None).
        A word may be marked from either end."""
        path = [tuple(cell) for cell in path]
        for word, places in self.places.items():
            if any(path in (place, place[::-1]) for place in places):
                if word in self.claims:
                    return "again", word
                self._claim(word, PLAYER, next(p for p in places if path in (p, p[::-1])))
                return "found", word
        self._miss()
        return "wrong", None

    def not_there(self, word):
        """The player says that this word is not on the sheet. True if that is right."""
        if word in self.claims:
            return False
        if self.places[word]:
            self.wrong.add(word)
            self._miss()
            return False
        self._claim(word, PLAYER, None)
        return True

    def hint(self):
        """(word, cell of its first letter) for a word that is still open, or None."""
        open_words = [w for w in self.open_words() if self.places[w]]
        if not open_words:
            return None
        # the same word again until it is found: a second hint should not open a second word
        word = next((w for w in open_words if w in self.hinted), open_words[0])
        if word not in self.hinted:
            self.hinted.add(word)
            self.hints += 1
            if self.mode != "calm":
                self.score = max(0, self.score - HINT)
        return word, self.places[word][0][0]

    def give_up(self):
        """Show the rest."""
        self.pause()
        self.gave_up = True
        for word in self.open_words():
            self.claims[word] = NOBODY, (self.places[word] or [None])[0]

    # ---------- the machine ----------
    def tick(self):
        """Called several times a second. The word that the machine has just claimed, or None."""
        if self.mode != "machine" or not self.running or self.elapsed < self.next_word:
            return None
        # long words are the easy ones; what is not on the sheet comes last
        word = max(self.open_words(), key=lambda w: (bool(self.places[w]), len(w)))
        self.next_word = self.elapsed + self.pace
        self._claim(word, MACHINE, (self.places[word] or [None])[0])
        return word

    def machine_progress(self):
        """0..1: how near the next word of the machine is."""
        return min(1.0, max(0.0, 1 - (self.next_word - self.elapsed) / self.pace))

    # ---------- counting ----------
    def _claim(self, word, who, path):
        self.claims[word] = who, path
        if who == PLAYER:
            points = LETTER * len(word) if path else ABSENT
            self.score += round(points * (1 + STREAK * min(self.streak, 4)))
            self.streak += 1
            self.best_streak = max(self.best_streak, self.streak)
        if self.over:
            self.pause()

    def _miss(self):
        self.misses += 1
        self.streak = 0
        if self.mode != "calm":
            self.score = max(0, self.score - MISS)

    def open_words(self):
        return [w for w in self.words if w not in self.claims]

    def count(self, who):
        return sum(owner == who for owner, _ in self.claims.values())

    @property
    def over(self):
        return len(self.claims) == len(self.words)

    @property
    def won(self):
        """Against the machine: more words than the machine. Else: everything found."""
        if self.gave_up or not self.over:
            return False
        return self.mode != "machine" or self.count(PLAYER) > self.count(MACHINE)

    @property
    def stars(self):
        """0 to 3. One for finishing, one without hints, one for few mistakes and a good time."""
        if not self.won:
            return 0
        good = self.misses <= len(self.words) / 4 and (
            self.mode == "calm" or self.elapsed <= PAR * len(self.words))
        return 1 + (self.hints == 0) + good


def line_between(start, end, rows, cols):
    """The cells from start to the end of the line nearest to the pointer: a word runs along one of 8
    directions, so the pointer does not have to hit the last letter exactly."""
    dr, dc = end[0] - start[0], end[1] - start[1]
    if not (dr or dc):
        return [start]
    angle = round(math.atan2(dr, dc) / (math.pi / 4)) * (math.pi / 4)
    step = round(math.sin(angle)), round(math.cos(angle))
    length = max(abs(dr), abs(dc))
    line = [(start[0] + i * step[0], start[1] + i * step[1]) for i in range(length + 1)]
    return [(r, c) for r, c in line if 0 <= r < rows and 0 <= c < cols]
