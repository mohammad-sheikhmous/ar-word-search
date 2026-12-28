"""Bent paper (bent.py): a sheet whose frame is no quadrilateral."""
import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.bent import NODES, find_mesh, surface_points, turn_bend
from ar_wordsearch.grid import CELL, detect
from ar_wordsearch.search import solve
from ar_wordsearch.tracker import TRACK, Tracker
from tests.synth import bent_sheet, desk, grid_letters, sheet, text_page

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER"]

class TestBentPaper(unittest.TestCase):
    def test_bent_sheet_is_read(self):
        for n in (10, 14):
            with self.subTest(size=n):
                frame = bent_sheet(n, 3, WORDS)
                self.assertIsNone(detect(frame, bent=False))       # one homography is not enough
                grid = detect(frame)
                self.assertEqual((grid.rows, grid.cols), (n, n))
                _, cells, found = solve(grid.warped, WORDS)
                truth = grid_letters(n, 3, WORDS)
                right = np.mean([[c[0][0] == t for c, t in zip(a, b)] for a, b in zip(cells, truth)])
                self.assertGreater(right, .95)
                self.assertTrue(all(found.values()))

    def test_flat_sheet_has_no_bend(self):
        self.assertIsNone(detect(sheet(12, 10, 0, 0, WORDS)).mesh)

    def test_text_and_desk_are_no_grid(self):
        for seed in range(4):
            for name, frame in (("text", text_page(seed=seed)), ("framed", text_page(True, seed)), ("desk", desk(seed))):
                with self.subTest(picture=name, seed=seed):
                    self.assertIsNone(find_mesh(cv.cvtColor(frame, cv.COLOR_BGR2GRAY)))

    def test_turning_the_bend_of_a_grid_that_is_not_square(self):
        rows, cols = 8, 12
        flat = np.float32(surface_points(rows, cols)[:, ::-1] * CELL).reshape(rows * NODES + 1, cols * NODES + 1, 2)
        turned = turn_bend(flat, 1, cols)
        self.assertEqual(turned.shape, (cols * NODES + 1, rows * NODES + 1, 2))
        want = np.float32(surface_points(cols, rows)[:, ::-1] * CELL).reshape(turned.shape)
        self.assertLess(np.abs(turned - want).max(), .01)
        bent = flat + np.random.default_rng(0).normal(0, 3, flat.shape).astype(np.float32)
        self.assertLess(np.abs(turn_bend(bent, 4, cols) - bent).max(), .01)

    def test_live_tracker_on_bent_paper(self):
        t = Tracker(WORDS, threaded=False)
        for _ in range(16):
            t.update(bent_sheet(12, 0, WORDS))
        self.assertEqual(t.state, TRACK)
        self.assertIsNotNone(t.bend)
        self.assertTrue(all(t.found.values()))

if __name__ == "__main__":
    unittest.main()
