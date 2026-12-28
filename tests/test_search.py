import os
import tempfile
import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.search import (DIRS, describe, find, find_all, load_words, search_all,
                                  right_way_up, search_free_paths, unrotate)

def cells_of(rows, special=None):
    """Letter rows -> reader output: every cell sure of its letter (score 0.9).
    special = {(r, c): [(letter, score)] * 3} replaces chosen cells."""
    cells = [[[(ch, 0.9), ("?", 0.0), ("?", 0.0)] for ch in row] for row in rows]
    for (r, c), cands in (special or {}).items():
        cells[r][c] = cands
    return cells

def plant(word, r, c, dr, dc, size=7, fill="X"):
    grid = [[fill] * size for _ in range(size)]
    for i, ch in enumerate(word):
        grid[r + dr * i][c + dc * i] = ch
    return ["".join(row) for row in grid]

class TestSearch(unittest.TestCase):
    def test_all_8_directions(self):
        for dr, dc in DIRS:
            with self.subTest(direction=(dr, dc)):
                cells = cells_of(plant("CAT", 3, 3, dr, dc))
                path, subs = find("CAT", cells)
                self.assertEqual(subs, 0)
                self.assertEqual(path[0], (3, 3))                     # start cell
                self.assertEqual(path[1], (3 + dr, 3 + dc))           # direction
                self.assertEqual(len(path), 3)

    def test_palindrome_counted_once(self):
        cells = cells_of(plant("LEVEL", 2, 1, 0, 1))
        self.assertEqual(len(find_all("LEVEL", cells)), 1)
        self.assertEqual(describe(find_all("LEVEL", cells)), "found")

    def test_repeated_word(self):
        rows = [list(r) for r in plant("DOG", 0, 0, 0, 1)]
        for i, ch in enumerate("DOG"):
            rows[5][2 + i] = ch                                       # a second DOG
        hits = find_all("DOG", cells_of(["".join(r) for r in rows]))
        self.assertEqual(len(hits), 2)
        self.assertEqual(describe(hits), "found (2 times)")

    def test_crossing_words_share_a_cell(self):
        rows = [list(r) for r in plant("CAT", 1, 1, 0, 1)]           # C A T across
        rows[2][1], rows[3][1] = "A", "R"                             # C A R down
        found = search_all(cells_of(["".join(r) for r in rows]), ["CAT", "CAR"])
        self.assertEqual(found["CAT"][0][0], found["CAR"][0][0])      # both start at the C
        self.assertEqual(found["CAT"][1] + found["CAR"][1], 0)

    def test_absent_word(self):
        cells = cells_of(plant("CAT", 0, 0, 0, 1))
        self.assertIsNone(find("ROBOT", cells))
        self.assertIsNone(search_all(cells, ["ROBOT"])["ROBOT"])      # tolerant search too
        self.assertEqual(describe([]), "not found")

    def test_free_path_search_uses_standard_hit_shape(self):
        cells = cells_of(["CAX", "XTX", "XXX"])
        hits = search_free_paths(cells, ["CAT"])
        self.assertEqual(hits["CAT"], [([(0, 0), (0, 1), (1, 1)], 0)])

    def test_tolerant_g_read_as_o(self):
        """Spec figure: G read as O, with G as 2nd candidate by a tiny margin."""
        unsure = [("O", 0.70), ("G", 0.69), ("Q", 0.60)]
        cells = cells_of(plant("GRID", 2, 0, 0, 1), {(2, 0): unsure})
        self.assertIsNone(find("GRID", cells))                        # not exact
        hit = search_all(cells, ["GRID"])["GRID"]
        self.assertEqual((hit[0][0], hit[1]), ((2, 0), 1))            # found with 1 swap
        self.assertEqual(describe([hit]), "found with doubt")

    def test_confident_cell_is_not_swapped(self):
        sure = [("O", 0.95), ("G", 0.50), ("Q", 0.40)]               # high score, big margin
        cells = cells_of(plant("GRID", 2, 0, 0, 1), {(2, 0): sure})
        self.assertIsNone(search_all(cells, ["GRID"])["GRID"])

    def test_unread_cell_can_be_swapped(self):
        """A cell under a hand is '?': it may count as one substitution."""
        cells = cells_of(plant("CAMERA", 1, 0, 0, 1), {(1, 3): [("?", 0.0)] * 3})
        self.assertEqual(search_all(cells, ["CAMERA"])["CAMERA"][1], 1)

    def test_exact_match_wins_over_doubtful_one(self):
        rows = [list(r) for r in plant("EDGE", 0, 0, 0, 1)]
        for i, ch in enumerate("EDGO"):
            rows[4][i] = ch                                           # near miss
        unsure = [("O", 0.6), ("E", 0.59), ("C", 0.5)]
        hits = find_all("EDGE", cells_of(["".join(r) for r in rows], {(4, 3): unsure}))
        self.assertEqual(len(hits), 1)                                # exact only
        self.assertEqual(search_all(cells_of(["".join(r) for r in rows], {(4, 3): unsure}),
                                    ["EDGE"])["EDGE"][1], 0)

    def test_what_proves_the_rotation(self):
        """One short word can stand on a wrongly turned sheet by chance, a long one cannot."""
        def hits(**found):
            return {w: ([([], found[w])] if w in found else []) for w in ("CAT", "EDGE", "CAMERA", "PIXEL", "ROBOT")}
        self.assertFalse(right_way_up(hits()))
        self.assertFalse(right_way_up(hits(EDGE=0)))
        self.assertFalse(right_way_up(hits(CAMERA=1, PIXEL=1)))             # found with doubt only
        self.assertTrue(right_way_up(hits(CAMERA=0)))
        self.assertTrue(right_way_up(hits(EDGE=0, CAT=0, PIXEL=0)))
        self.assertFalse(right_way_up(hits(CAMERA=0), free_path=True))

    def test_unrotate_all_turns(self):
        """A cell of cv.rotate(grid) maps back to the same label in the original grid."""
        rows, cols = 3, 5                                             # not square on purpose
        labels = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
        codes = [None, cv.ROTATE_90_CLOCKWISE, cv.ROTATE_180, cv.ROTATE_90_COUNTERCLOCKWISE]
        for turn, code in enumerate(codes):
            rotated = labels if code is None else cv.rotate(labels, code)
            for r in range(rotated.shape[0]):
                for c in range(rotated.shape[1]):
                    with self.subTest(turn=turn, cell=(r, c)):
                        self.assertEqual(rotated[r, c], labels[unrotate(r, c, turn, rows, cols)])

    def test_load_words(self):
        path = os.path.join(tempfile.mkdtemp(), "w.txt")
        with open(path, "w", encoding="utf-8-sig") as f:              # with a BOM
            f.write("camera\n\nPixel \nCAMERA\nice cream\n")
        self.assertEqual(load_words(path), ["CAMERA", "PIXEL", "ICECREAM"])

if __name__ == "__main__":
    unittest.main()
