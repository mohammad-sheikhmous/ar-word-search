import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.tracker import (LOST, SEARCH, SMALL, TRACK, VOTES, Tracker, moved_letters, sharpness,
                                   transform)
from tests.synth import sheet

WORDS = ["CAMERA", "PIXEL", "KERNEL"]

EMPTY = np.full((720, 1280, 3), 110, np.uint8)

def view(angle=0, tilt=0, seed=0):
    return sheet(12, angle, tilt, seed, WORDS)

def started(frame):
    t = Tracker(WORDS, threaded=False)
    for _ in range(12):
        t.update(frame)
    return t

def corner_error(t, angle=0, tilt=0):
    """Distance from the tracked corners to the true ones (known from the generator)."""
    paper = np.float32([[0, 0], [700, 0], [700, 900], [0, 900]])
    M = cv.getRotationMatrix2D((350, 450), angle, .68)
    dst = cv.transform(paper[None], M)[0] + np.float32([290, -90])
    dst[0, 0] += tilt
    dst[1, 0] -= tilt
    H = cv.getPerspectiveTransform(paper, dst.astype(np.float32))
    truth = transform([[60, 110], [640, 110], [640, 690], [60, 690]], H)
    return min(np.linalg.norm(np.roll(truth, k, axis=0) - t.quad, axis=1).max()
               for k in range(4))

class TestTracker(unittest.TestCase):
    def test_reads_and_finds(self):
        t = started(view(10))
        self.assertEqual(t.state, TRACK)
        for w in WORDS:
            self.assertIsNotNone(t.line_ends(w))

    def test_follows_moving_paper_with_few_detections(self):
        t = started(view(0))
        searches, start = t.searches, t.detections
        for i in range(1, 91):
            f = view(i * 0.5, i % 45)
            self.assertEqual(t.update(f), TRACK)
        self.assertLess(corner_error(t, i * 0.5, i % 45), 6)
        self.assertLessEqual(t.detections - start, 90 * 0.2)
        self.assertEqual(t.searches, searches)       # same letters, no new search

    def test_static_scene_detection_rate(self):
        t = started(view())
        start = t.detections
        for _ in range(100):
            t.update(view())
        self.assertLessEqual(t.detections - start, 20)

    def test_hand_over_a_quarter(self):
        clean = view(5)
        t = started(clean)
        q = t.quad
        hand = clean.copy()
        a, b = q[1], q[2]
        poly = np.int32([a + (q[0] - a) * .22, a, b, b + (q[3] - b) * .22])
        cv.fillConvexPoly(hand, poly, (90, 120, 190))
        for _ in range(70):
            self.assertEqual(t.update(hand), TRACK)
        self.assertLess(corner_error(t, 5), 6)

    def test_blurred_frames_are_not_read(self):
        t = Tracker(WORDS, threaded=False)
        for _ in range(3):
            t.update(view())
        before = t.count.sum()
        t.update(cv.GaussianBlur(view(), (9, 9), 3))
        self.assertEqual(t.count.sum(), before)

    def test_lost_then_recovered(self):
        t = started(view())
        searches = t.searches
        for _ in range(5):
            t.update(np.full((720, 1280, 3), 110, np.uint8))
        self.assertEqual(t.state, LOST)
        for _ in range(5):
            t.update(view(90))
        self.assertEqual((t.state, t.searches), (TRACK, searches))

    def test_gone_for_long(self):
        t = started(view())
        for _ in range(60):
            t.update(np.full((720, 1280, 3), 110, np.uint8))
        self.assertEqual(t.state, SEARCH)

    def test_replaced_paper(self):
        t = started(view(seed=0))
        old = t.matrix
        for _ in range(90):
            t.update(view(seed=7))
        self.assertEqual(t.state, TRACK)
        self.assertNotEqual(t.matrix, old)

    def test_replaced_paper_answers_dropped_quickly(self):
        """The old answers must not stay on a new paper (they stayed ~32 frames before)."""
        t = started(view(seed=0))
        for i in range(12):
            t.update(view(seed=7))
            if t.state != TRACK:
                break
        self.assertLess(i, 12)

    def test_upside_down_and_sideways(self):
        for angle in (90, 180, 270):
            with self.subTest(angle=angle):
                t = started(view(angle))
                self.assertTrue(all(t.found.values()))
                self.assertEqual(t.matrix[0][:6], "CAMERA")

    def test_near_miss_words_are_not_announced(self):
        """One letter of a word is another one on the sheet: the word is absent."""
        t = Tracker(["ROBOT", *WORDS], threaded=False)
        frame = sheet(12, 4, 0, 3, ["ROBOT", "CAMERX", "PIXEZ", "KERNEW"])
        for _ in range(20):
            t.update(frame)
        self.assertEqual([w for w, hit in t.found.items() if hit], ["ROBOT"])

    def test_same_sheet_gets_its_answers_back(self):
        """Away for longer than LOST_FRAMES, then back and turned: nothing is lost."""
        t = started(view())
        before = t.matrix, t.count.sum()
        for _ in range(60):
            t.update(EMPTY)
        self.assertEqual((t.state, t.matrix), (SEARCH, None))
        for _ in range(4):
            t.update(view(180))
        self.assertEqual((t.state, t.matrix, t.recalls), (TRACK, before[0], 1))
        self.assertGreaterEqual(t.count.sum(), before[1])

    def test_other_sheet_gets_no_old_answers(self):
        t = started(view())
        for _ in range(60):
            t.update(EMPTY)
        for _ in range(12):
            t.update(sheet(12, 0, 0, 9, ["CORNER"]))
        self.assertEqual((t.state, t.recalls), (TRACK, 0))
        self.assertFalse(any(t.found.values()))

    def test_larger_grid_replaces_a_part_of_it(self):
        """Locked while only a part of the sheet was in view: the letters still match, but two
        detections of a larger grid restart the reading."""
        t = started(sheet(10, seed=0, words=WORDS))
        frame = view()
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        small = cv.resize(gray, (640, 360), interpolation=cv.INTER_AREA)
        for state in (TRACK, SEARCH):
            t._correct(frame, gray, small, .5, np.ones((10, 10), bool))
            self.assertEqual(t.state, state)

    def test_closer_sheet_is_read_again(self):
        t = started(view())
        for _ in range(250):
            t.update(view())
        self.assertEqual(t.count.min(), VOTES)            # finished
        t.vote_px = t.cell_px() / 1.5                     # as if these votes came from far away
        for _ in range(12):
            t.update(view())
        self.assertLess(t.count.max(), VOTES)
        self.assertAlmostEqual(t.vote_px, t.cell_px(), delta=1)
        self.assertTrue(all(t.found.values()))

    def test_moved_letter_is_not_hidden(self):
        t = started(view())
        now, cells = np.roll(t.ref, 2, axis=1), np.zeros((12, 12), bool)
        cells[3:6, 3:6] = True
        now[4 * SMALL:5 * SMALL, 4 * SMALL:5 * SMALL] = 120               # a finger on one cell
        seen = moved_letters(t.ref, now, cells)
        self.assertFalse(seen[4, 4])
        self.assertEqual(seen.sum(), 8)

    def test_sharpness_ignores_the_light(self):
        ref = started(view()).ref
        full = sharpness(ref, 12, 12)
        dark = sharpness(np.uint8(ref * .4), 12, 12)
        self.assertAlmostEqual(dark / full, 1, delta=.15)
        self.assertLess(sharpness(cv.GaussianBlur(ref, (0, 0), 2), 12, 12), .5 * full)

if __name__ == "__main__":
    unittest.main()
