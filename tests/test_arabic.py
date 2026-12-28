"""B1: Arabic letters. Uses only the stored templates and the printed test sheet (no Pillow)."""
import os
import tempfile
import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch import arabic
from ar_wordsearch.grid import CELL, detect
from ar_wordsearch.overlay import put_text
from ar_wordsearch.search import find, load_words, solve
from ar_wordsearch.tracker import TRACK, Tracker
from evaluate.common import to_frame

ROOT = os.path.join(os.path.dirname(__file__), "..")
SHEET = os.path.join(ROOT, "examples", "Arabic Examples")

def glyph_cell(ch, erase_dots=False):
    """A 48x48 cell with the stored picture of letter ch (dark on light)."""
    k = arabic.ALPHABET.index(ch)
    g = arabic.GLYPH[k, :, :arabic.GLYPH_W[k]]
    if erase_dots:                                   # keep only the largest piece: the body
        n, labels, st, _ = cv.connectedComponentsWithStats(np.uint8(g > 127))
        g = np.uint8(labels == 1 + np.argmax(st[1:, cv.CC_STAT_AREA])) * 255
    s = 38 / max(g.shape)                           # like a printed sheet: fills ~80 % of the cell
    g = cv.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))), interpolation=cv.INTER_AREA)
    out = np.zeros((CELL, CELL), np.uint8)
    y, x = (CELL - g.shape[0]) // 2, (CELL - g.shape[1]) // 2
    out[y:y + g.shape[0], x:x + g.shape[1]] = g
    return np.uint8(235 - out.astype(np.int32) * 200 // 255)

def sheet_frame(scale=0.42, angle=10):
    page = cv.imread(os.path.join(SHEET, "sheet.png"))
    frame = to_frame(page, scale, angle, border=cv.BORDER_CONSTANT)
    frame[frame.sum(axis=2) == 0] = 110
    return frame

class TestArabicLetters(unittest.TestCase):
    def test_all_28_letters(self):
        for ch in arabic.ALPHABET:
            with self.subTest(letter=ch):
                self.assertEqual(arabic.read_cell(glyph_cell(ch))[0][0], ch)

    def test_dots_decide_inside_a_group(self):
        """Same body, the dots are the only difference: without its dot, خ is ح, ذ is د, ز is ر."""
        for dotted, plain in (("خ", "ح"), ("ذ", "د"), ("ز", "ر"), ("ض", "ص"), ("غ", "ع")):
            with self.subTest(letter=dotted):
                self.assertEqual(arabic.read_cell(glyph_cell(dotted, erase_dots=True))[0][0], plain)

    def test_dot_count_and_side(self):
        cell = glyph_cell("ب")
        body, dots, _ = arabic.segment(cell)
        self.assertEqual((len(dots), arabic.dot_side(dots, body)), (1, "below"))
        body, dots, _ = arabic.segment(glyph_cell("ش"))
        self.assertEqual(arabic.dot_side(dots, body), "above")
        body, dots, _ = arabic.segment(glyph_cell("ج"))      # dot inside the lower bowl
        self.assertEqual(arabic.dot_side(dots, body), "below")
        self.assertEqual(arabic.segment(glyph_cell("ا"))[1], [])

    def test_word_list_spellings(self):
        path = os.path.join(tempfile.mkdtemp(), "w.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("أسد\nمدرسة\nمُدرِّس\nأسد\n")
        self.assertEqual(load_words(path), ["اسد", "مدرسه", "مدرس"])

    def test_right_to_left_is_one_of_the_8_directions(self):
        row = [[(ch, 1.0)] * 3 for ch in "سلكب"]       # printed left to right: س ل ك ب
        self.assertIsNotNone(find("بكلس", [row]))      # read right to left: ب ك ل س

    def test_words_are_drawn_with_joined_letters(self):
        """كتب بتنكتب قطعة وحدة، ودار تلات قطع لأن د و ا و ر ما بيتصلوا باللي بعدهم."""
        for word, bodies in (("كلم", 1), ("دار", 3), ("سلام", 2)):
            image = np.uint8(arabic.word_image(word, 60) > 100)
            count, _, stats, _ = cv.connectedComponentsWithStats(image)
            self.assertEqual(int((stats[1:, cv.CC_STAT_AREA] > 60).sum()), bodies, word)

    def test_status_bar_draws_arabic(self):
        view = np.zeros((40, 200, 3), np.uint8)
        put_text(view, "روبوت x2", (5, 30), 0.55, (255, 255, 255))
        self.assertGreater(int(view.sum()), 0)

@unittest.skipUnless(os.path.exists(os.path.join(SHEET, "sheet.png")), "Arabic Examples missing")
class TestArabicSheet(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(SHEET, "truth.txt"), encoding="utf-8") as f:
            self.truth = [line.split() for line in f if line.strip()]
        self.words = load_words(os.path.join(SHEET, "words.txt"))

    def test_sheet_in_hold_out_font(self):
        """The sheet uses Simplified Arabic, which is not a template font."""
        for angle in (10, 90, 200):
            with self.subTest(angle=angle):
                g = detect(sheet_frame(angle=angle))
                self.assertEqual((g.rows, g.cols), (10, 10))
                _, cells, found = solve(g.warped, self.words)
                right = sum(cells[r][c][0][0] == self.truth[r][c] for r in range(10) for c in range(10))
                self.assertGreaterEqual(right, 93)
                self.assertGreaterEqual(sum(v is not None for v in found.values()), 7)
                self.assertIsNone(found["قلم"])            # not in the grid

    def test_all_reference_sheets(self):
        for n in (8, 11, 13, 16):
            with self.subTest(size=n):
                with open(os.path.join(SHEET, f"truth_arabic_{n}.txt"), encoding="utf-8") as f:
                    truth = [line.split() for line in f if line.strip()]
                words = load_words(os.path.join(SHEET, f"arabic_{n}.txt"))
                _, cells, found = solve(detect(cv.imread(os.path.join(SHEET, f"arabic_{n}.png"))).warped, words)
                self.assertEqual([[c[0][0] for c in row] for row in cells], truth)
                self.assertTrue(all(found.values()))

    def test_live_tracker(self):
        t = Tracker(self.words, threaded=False)
        for _ in range(15):
            t.update(sheet_frame())
        self.assertEqual(t.state, TRACK)
        self.assertGreaterEqual(sum(h is not None for h in t.found.values()), 7)

if __name__ == "__main__":
    unittest.main()
