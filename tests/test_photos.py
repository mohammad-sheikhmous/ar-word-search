"""Real camera photos of the example_1 sheet (examples/Low-light Examples/1.jpg .. 14.jpg): shadow, glare, bent paper,
rotations. Skipped when the folder is missing."""
import os
import unittest
import cv2 as cv
from ar_wordsearch.grid import detect
from ar_wordsearch.search import load_words
from ar_wordsearch.tracker import TRACK, Tracker

ROOT = os.path.join(os.path.dirname(__file__), "..")
PHOTOS = os.path.join(ROOT, "examples", "Low-light Examples")

def photo(i):
    img = cv.imread(os.path.join(PHOTOS, f"{i}.jpg"))
    s = 1280 / max(img.shape[:2])                       # the size a camera frame has
    return cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)

@unittest.skipUnless(os.path.isdir(PHOTOS), "photos not present")
class TestRealPhotos(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "examples", "truth_example_1.txt")) as f:
            self.truth = [line.split() for line in f if line.strip()]
        self.words = load_words(os.path.join(ROOT, "examples", "words.txt"))

    def test_grid_found_in_every_photo(self):
        """Photos 2, 4, 5 (strong shadow) gave no grid at first. In photo 6 a frame corner is out
        of view: the grid is found from its letters (bent.py)."""
        for i in range(1, 15):
            with self.subTest(photo=i):
                g = detect(photo(i))
                self.assertIsNotNone(g)
                self.assertEqual((g.rows, g.cols), (10, 10))

    def test_bent_paper_and_glare_read_by_the_app(self):
        """Photos 3 (glare), 12 and 14 (bent): the lattice fit made 16-22 letters wrong before."""
        for i in (3, 12, 14):
            with self.subTest(photo=i):
                t = Tracker(self.words, threaded=False)
                for _ in range(20):
                    t.update(photo(i))
                self.assertEqual(t.state, TRACK)
                right = sum(t.matrix[r][c] == self.truth[r][c] for r in range(10) for c in range(10))
                self.assertGreaterEqual(right, 98)
                self.assertIsNone(t.found["ROBOT"])                                # not on the sheet
                self.assertEqual(sum(h is not None for h in t.found.values()), 8)

if __name__ == "__main__":
    unittest.main()
