import os
import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from tests.synth import desk, paper_to_image, sheet, text_page

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")

class TestGrid(unittest.TestCase):
    def test_sizes_and_poses(self):
        for n in (8, 10, 12, 16):
            for angle, tilt in ((0, 0), (15, 40), (100, 0), (200, 30)):
                with self.subTest(n=n, angle=angle, tilt=tilt):
                    g = detect(sheet(n, angle, tilt))
                    self.assertIsNotNone(g)
                    self.assertEqual((g.rows, g.cols), (n, n))

    def test_noisy_frames(self):
        """Camera noise and salt-and-pepper used to hide the lattice (median in analyse)."""
        rng = np.random.default_rng(0)
        clean = sheet(12, 10, 20).astype(float)
        noisy = np.clip(clean + rng.normal(0, 22, clean.shape), 0, 255).astype(np.uint8)
        pepper = sheet(12, 10, 20)
        u = rng.random(pepper.shape[:2])
        pepper[u < .02], pepper[u > .98] = 0, 255
        for name, frame in (("gaussian 22", noisy), ("salt and pepper", pepper)):
            with self.subTest(name):
                g = detect(frame)
                self.assertIsNotNone(g)
                self.assertEqual((g.rows, g.cols), (12, 12))

    def test_small_grid(self):
        """A 12x12 grid with ~12 px cells (below the old 3 % size limit)."""
        g = detect(sheet(12, zoom=0.25))
        self.assertIsNotNone(g)
        self.assertEqual((g.rows, g.cols), (12, 12))

    def test_cell_map_and_neighbors(self):
        """T2 cell map: each cell's centre in the original image (through H_inv)
        and its 8 neighbours (fewer at the edges)."""
        n, angle, tilt = 10, 10, 30
        g = detect(sheet(n, angle, tilt))
        self.assertIsNotNone(g)
        # true centre of cell (r, c): middle of the cell on the paper, mapped into the frame
        step = 580 / n
        M = paper_to_image(angle, tilt)
        for r, c in ((0, 0), (0, 9), (4, 6), (9, 3), (9, 9)):
            with self.subTest(cell=(r, c)):
                paper_pt = np.float32([[[60 + (c + .5) * step, 110 + (r + .5) * step]]])
                truth = cv.perspectiveTransform(paper_pt, M)[0, 0]
                # a cell is ~39 px wide here (58 px x zoom 0.68); measured error <= 3.5 px.
                # Allow 15 % of a cell: far inside the right cell
                self.assertLess(np.linalg.norm(g.center(r, c) - truth), 0.15 * step * 0.68)
        # neighbours: 3 at a corner, 5 on an edge, 8 inside; never the cell itself
        self.assertEqual(sorted(g.neighbors(0, 0)), [(0, 1), (1, 0), (1, 1)])
        self.assertEqual(len(g.neighbors(0, 5)), 5)
        self.assertEqual(len(g.neighbors(9, 4)), 5)
        self.assertEqual(sorted(g.neighbors(5, 6)),
                         [(4, 5), (4, 6), (4, 7), (5, 5), (5, 7), (6, 5), (6, 6), (6, 7)])
        for r in range(n):
            for c in range(n):
                for rr, cc in g.neighbors(r, c):
                    self.assertTrue(0 <= rr < n and 0 <= cc < n)
                    self.assertIn((r, c), g.neighbors(rr, cc))    # symmetric

    def test_rejects_empty(self):
        self.assertIsNone(detect(np.full((720, 1280, 3), 200, np.uint8)))

    def test_rejects_text_page_and_desk(self):
        """Spec T2: 'no grid found' for a text page or an empty surface."""
        for name, img in (("text", text_page()), ("framed text", text_page(framed=True)),
                          ("desk", desk())):
            with self.subTest(name):
                self.assertIsNone(detect(img))

    @unittest.skipUnless(os.path.isdir(EXAMPLES), "examples/ folder missing")
    def test_real_examples(self):
        """The two provided sheets: right size, and the paper edge is not picked."""
        for name, n in (("example_1.png", 10), ("example_2.jpg", 12)):
            with self.subTest(name):
                img = cv.imread(os.path.join(EXAMPLES, name))
                g = detect(img)
                self.assertIsNotNone(g)
                self.assertEqual((g.rows, g.cols), (n, n))
                # the grid frame covers well under half of the paper photo
                self.assertLess(cv.contourArea(g.corners) / (img.shape[0] * img.shape[1]), 0.5)

    @unittest.skipUnless(os.path.isdir(EXAMPLES), "examples/ folder missing")
    def test_rejects_sheet_without_grid(self):
        """Example 2 with the grid painted over: title and word list only."""
        img = cv.imread(os.path.join(EXAMPLES, "example_2.jpg"))
        cv.fillConvexPoly(img, np.int32([[440, 128], [900, 195], [848, 685], [352, 606]]),
                          (238, 238, 238))
        self.assertIsNone(detect(img))

if __name__ == "__main__":
    unittest.main()
