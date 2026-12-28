import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.bent import centers, surface_points
from ar_wordsearch.grid import CELL
from ar_wordsearch.overlay import (ALPHA, GLOW, MARGIN, THICK, Canvas, Smoother, StatusBar, _lab, palette,
                                   project, word_chips)
from ar_wordsearch.tracker import READ, TRACK, Tracker, rect, transform
from tests.synth import sheet

ROWS, COLS = 6, 8
HITS = {"WORD": [([(1, 1), (1, 2), (1, 3), (1, 4)], 0)]}     # one word, row 1, cols 1-4
QUAD = np.float32([[300, 150], [900, 210], [860, 600], [330, 640]])   # tilted paper

def blank():
    return np.full((720, 1280, 3), 128, np.uint8)

def to_image(r, c):
    """Centre of cell (r, c) in the frame, through the same grid -> image homography."""
    H = cv.getPerspectiveTransform(rect(ROWS, COLS), QUAD)
    x, y = transform([((c + .5) * CELL, (r + .5) * CELL)], H)[0]
    return int(round(y)), int(round(x))

class TestOverlay(unittest.TestCase):
    def setUp(self):
        self.canvas = Canvas()
        self.canvas.update(ROWS, COLS, 0, HITS, ["WORD"])

    def test_line_through_both_end_centres(self):
        frame = blank()
        project(frame, self.canvas, QUAD, ROWS, COLS)
        for cell in ((1, 1), (1, 4), (1, 2)):                 # both ends and a middle cell
            self.assertTrue((frame[to_image(*cell)] != 128).any(), cell)
        for cell in ((4, 1), (1, 6), (3, 3)):                 # cells not on the word
            self.assertTrue((frame[to_image(*cell)] == 128).all(), cell)

    def test_rounded_ends(self):
        r = int(THICK * CELL) // 2                            # line radius in canvas pixels
        ex, ey = int(1.5 * CELL) + MARGIN, int(1.5 * CELL) + MARGIN             # centre of the first cell
        d = int(0.65 * r)
        self.assertAlmostEqual(int(self.canvas.layer[ey - d, ex - d, 3]), 255 * ALPHA, delta=2)   # inside the round cap
        d = int(0.8 * r)
        self.assertEqual(self.canvas.layer[ey - d, ex - d, 3], 0)     # a square cap would cover it

    def test_curved_path_keeps_its_turn_in_canvas(self):
        curved = Canvas()
        hits = {"WORD": [([(1, 1), (2, 2), (1, 3)], 0)]}
        curved.update(ROWS, COLS, 0, hits, ["WORD"])
        self.assertGreater(curved.layer[int(2.5 * CELL) + MARGIN, int(2.5 * CELL) + MARGIN, 3], 0)

    def test_redrawn_only_when_results_change(self):
        self.assertFalse(self.canvas.update(ROWS, COLS, 0, HITS, ["WORD"]))
        self.assertEqual(self.canvas.redraws, 1)
        other = {"WORD": [([(2, 1), (2, 2), (2, 3), (2, 4)], 0)]}
        self.assertTrue(self.canvas.update(ROWS, COLS, 0, other, ["WORD"]))
        self.assertEqual(self.canvas.redraws, 2)

    def test_covered_cells_are_not_drawn(self):
        covered = np.zeros((ROWS, COLS), bool)
        covered[1, 1] = True
        frame = blank()
        project(frame, self.canvas, QUAD, ROWS, COLS, covered)
        self.assertTrue((frame[to_image(1, 1)] == 128).all())        # hidden cell: untouched
        self.assertTrue((frame[to_image(1, 3)] != 128).any())        # rest of the line: drawn

    def test_smoother_removes_jitter_without_lag(self):
        rng = np.random.default_rng(0)
        s, raw, smooth = Smoother(), [], []
        for _ in range(100):                                  # still paper, 0.5 px noise
            q = QUAD + rng.normal(0, 0.5, QUAD.shape).astype(np.float32)
            raw.append(q)
            smooth.append(s.update(q).copy())
        self.assertLess(np.std(smooth[20:], axis=0).mean(), 0.6 * np.std(raw[20:], axis=0).mean())
        moved = s.update(QUAD + 40)                           # a real, fast move: follow at once
        self.assertLess(np.abs(moved - (QUAD + 40)).max(), 1.0)

    def test_letters_stay_readable_under_a_line(self):
        """Half transparent: a black letter under a line stays darker than white paper under it."""
        frame = np.full((720, 1280, 3), 255, np.uint8)
        y, x = to_image(1, 2)
        frame[y - 2:y + 3, x - 2:x + 3] = 0
        project(frame, self.canvas, QUAD, ROWS, COLS)
        self.assertGreater(int(frame[to_image(1, 3)].sum()) - int(frame[y, x].sum()), 300)

    def test_line_follows_bent_paper(self):
        """The line goes through the letter centres of the surface, not straight."""
        bend = np.float32(surface_points(ROWS, COLS)[:, ::-1] * CELL).reshape(ROWS * 4 + 1, COLS * 4 + 1, 2)
        bend[..., 1] += 30 * np.sin(np.pi * bend[..., 0] / (COLS * CELL))
        canvas = Canvas()
        canvas.update(ROWS, COLS, 0, HITS, ["WORD"], bend)
        for r, c in HITS["WORD"][0][0]:
            x, y = np.int32(centers(ROWS, COLS, bend)[r, c]) + MARGIN
            self.assertGreater(canvas.layer[y, x, 3], 0)

    def test_every_word_has_its_own_colour(self):
        for n in (9, 16, 24):
            colors = _lab(palette(n))
            gaps = np.linalg.norm(colors[:, None] - colors[None], axis=2) + 999 * np.eye(n)
            self.assertGreater(gaps.min(), 12)

    def test_status_bar_wraps_and_avoids_the_grid(self):
        class T:                                              # minimal tracker stand-in
            state, rows, cols, count, quad = TRACK, 12, 12, np.full((12, 12), 15), QUAD
            hits = {"PHOTOGRAPHY": [([(0, 0)], 0)], "MATRIX": [([(0, 0)], 1)]}
        words = ["PHOTOGRAPHY", "MATRIX"] + [f"LONGWORD{i}" for i in range(16)]
        bar, chips = StatusBar(), word_chips(T, words)
        top, h = bar.draw(blank(), T, chips, 20.0, QUAD + [0, 90])
        self.assertLess(top, 60)                              # paper is low: words at the top
        self.assertGreater(h, 3 * StatusBar.ROW)              # they need several lines
        top, h = bar.draw(blank(), T, chips, 20.0, QUAD - [0, 140])
        self.assertEqual(top + h, 720)                        # paper near the top: bottom

    def test_nothing_is_called_missing_before_reading(self):
        class T:
            state, hits = READ, {}
        self.assertEqual([c[2] for c in word_chips(T, ["CAT"])], [None])
        T.state = TRACK
        self.assertEqual([c[2] for c in word_chips(T, ["CAT"])], [False])

class TestInk(unittest.TestCase):
    """The lines of the application: the photo is multiplied by them, like by a highlighter."""
    INK = palette(2, ink=True)

    def inked(self, paper, letter=None, words=("WORD",), hits=HITS):
        frame = np.full((720, 1280, 3), paper, np.uint8)
        if letter:
            y, x = to_image(*letter)
            frame[y - 2:y + 3, x - 2:x + 3] = 0
        canvas = Canvas(ink=True)
        canvas.update(ROWS, COLS, 0, hits, list(words))
        project(frame, canvas, QUAD, ROWS, COLS)
        return frame

    def test_white_paper_takes_the_colour_and_a_black_letter_stays_black(self):
        frame = self.inked(255, letter=(1, 2))
        np.testing.assert_allclose(frame[to_image(1, 3)], self.INK[0], atol=3)
        self.assertLess(frame[to_image(1, 2)].max(), 40)
        self.assertEqual(frame[to_image(3, 3)].min(), 255)             # beside the line: as it was

    def test_ink_shines_in_the_shade(self):
        """On dark paper the line is brighter than the paper times the ink, and the paper stays as it is."""
        frame = self.inked(130)
        shown, dull = frame[to_image(1, 3)].astype(float), np.multiply(self.INK[0], 130 / 255)
        self.assertGreater(shown.max(), 1.5 * dull.max())
        self.assertLessEqual(shown.max(), GLOW)
        self.assertEqual(set(frame[to_image(3, 3)]), {130})

    def test_a_crossing_has_the_colour_between_both(self):
        """Not the product of the two, which would be dark: the letter there must be read too."""
        hits = {"ONE": HITS["WORD"], "TWO": [([(0, 2), (1, 2), (2, 2)], 0)]}
        frame = self.inked(255, words=hits, hits=hits)
        np.testing.assert_allclose(frame[to_image(1, 2)], np.mean(self.INK, axis=0), atol=4)
        np.testing.assert_allclose(frame[to_image(2, 2)], self.INK[1], atol=3)

    def test_every_ink_is_different_and_good_for_black_letters(self):
        for n in (10, 16, 24):
            inks = palette(n, ink=True)
            lab = _lab(inks, 1.0)
            gaps = np.linalg.norm(lab[:, None] - lab[None], axis=2) + 999 * np.eye(n)
            self.assertGreater(gaps.min(), 15)
            parts = np.float64(inks)[:, ::-1] / 255
            parts = np.where(parts <= .04045, parts / 12.92, ((parts + .055) / 1.055) ** 2.4)
            contrast = (parts @ (.2126, .7152, .0722) + .05) / .05
            self.assertGreater(contrast.min(), 5)                          # WCAG asks for 4.5 : 1

    def test_two_numbers_in_one_cell_stand_in_opposite_corners(self):
        hits = {"ONE": HITS["WORD"], "TWO": [([(0, 2), (1, 2), (2, 2)], 0)]}
        for ink in (False, True):
            plain, numbered = Canvas(ink), Canvas(ink)
            numbered.show_numbers = True
            for canvas in (plain, numbered):
                canvas.update(ROWS, COLS, 0, hits, list(hits))
            cell = np.s_[MARGIN + CELL:MARGIN + 2 * CELL, MARGIN + 2 * CELL:MARGIN + 3 * CELL]
            new = (plain.layer[cell] != numbered.layer[cell]).any(axis=2)
            half = CELL // 2
            corners = [new[r:r + half, c:c + half].any() for r in (0, half) for c in (0, half)]
            self.assertEqual(corners, [True, False, False, True])

WORDS = ["CAMERA", "PIXEL", "KERNEL"]

def started(frame):
    t = Tracker(WORDS, threaded=False)
    for _ in range(12):
        t.update(frame)
    return t

class TestOverlayOnTracker(unittest.TestCase):
    def test_no_line_pixels_over_a_hand(self):
        """A hand over the left 22 % of the grid hides the start of the words."""
        clean = sheet(12, 5, 0, 0, WORDS)
        t = started(clean)
        q = t.quad
        a, b = q[0], q[3]
        hand_poly = np.int32([a, a + (q[1] - a) * .22, b + (q[2] - b) * .22, b])
        hand = clean.copy()
        cv.fillConvexPoly(hand, hand_poly, (90, 120, 190))
        for _ in range(6):
            t.update(hand)
        self.assertEqual(t.state, TRACK)
        canvas = Canvas()
        canvas.update(t.rows, t.cols, t.turn, t.hits, WORDS, t.bend)
        frame = hand.copy()
        drawn = project(frame, canvas, t.quad, t.rows, t.cols, t.covered)
        inside = np.zeros(frame.shape[:2], np.uint8)
        cv.fillConvexPoly(inside, hand_poly, 255)
        inside = cv.erode(inside, np.ones((5, 5), np.uint8))       # ignore the anti-aliased rim
        self.assertEqual(int((drawn[inside > 0] > 0).sum()), 0)     # nothing over the hand
        self.assertGreater(int((drawn > 0).sum()), 1000)              # lines still drawn elsewhere

    def test_mirror_option(self):
        """A mirroring webcam shows the letters reversed; --mirror flips them back."""
        mirrored = cv.flip(sheet(12, 0, 0, 0, WORDS), 1)
        plain = started(mirrored)
        fixed = started(cv.flip(mirrored, 1))                  # what --mirror does
        self.assertEqual(sum(h is not None for h in fixed.found.values()), 3)
        self.assertLess(sum(h is not None for h in plain.found.values()), 3)

if __name__ == "__main__":
    unittest.main()
