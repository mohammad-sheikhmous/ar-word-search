import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import CELL, detect
from ar_wordsearch.letters import TEMPLATES, extract_features, holes, read_cell, read_grid
from ar_wordsearch.sheet_reader import unit, use_own_letters
from evaluate.common import example, grid_accuracy, to_frame
from tests.synth import grid_letters, sheet

ALPHABET = [chr(c) for c in range(65, 91)]

def hershey_cell(ch, font, height=0.5, thick=10, px=CELL):
    """Dark letter on light paper, CELL x CELL; px < CELL imitates a small cell in the photo."""
    big = 4 * CELL
    img = np.zeros((big, big), np.uint8)
    scale = height * big / cv.getTextSize("H", font, 1, thick)[0][1]
    (w, h), _ = cv.getTextSize(ch, font, scale, thick)
    cv.putText(img, ch, ((big - w) // 2, (big + h) // 2), font, scale, 255, thick, cv.LINE_AA)
    img = 235 - img.astype(np.float32) * 205 / 255
    img = cv.resize(img, (px, px), interpolation=cv.INTER_AREA)
    return cv.resize(img, (CELL, CELL)).astype(np.uint8)

def wrong_letters(**kw):
    return [f"{ch}->{read_cell(hershey_cell(ch, **kw))[0][0]}" for ch in ALPHABET
            if read_cell(hershey_cell(ch, **kw))[0][0] != ch]

class TestLetters(unittest.TestCase):
    def test_all_26_letters_in_template_fonts(self):
        for font in (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX,
                     cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX):
            with self.subTest(font=font):
                self.assertEqual(wrong_letters(font=font), [])

    def test_hold_out_styles(self):
        """Stroke widths, cell size and a font (PLAIN) that are not in the template bank."""
        cases = {"thin strokes": dict(font=cv.FONT_HERSHEY_SIMPLEX, height=0.45, thick=5),
                 "thick strokes": dict(font=cv.FONT_HERSHEY_SIMPLEX, height=0.55, thick=16),
                 "30 px cell": dict(font=cv.FONT_HERSHEY_DUPLEX, thick=9, px=30),
                 "PLAIN font": dict(font=cv.FONT_HERSHEY_PLAIN, thick=6)}
        for name, kw in cases.items():
            with self.subTest(name):
                self.assertEqual(wrong_letters(**kw), [])

    def test_hold_out_truetype_fonts(self):
        """Windows fonts drawn with Pillow (dev only); skipped if Pillow or fonts are missing."""
        try:
            from evaluate.cells import available_ttf, cell
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        fonts = {k: v for k, v in available_ttf().items()
                 if k in ("arial_bold", "tahoma_bold", "calibri_bold", "verdana_bold")}
        if not fonts:
            self.skipTest("fonts not found")
        right = [read_cell(cell(ch, path))[0][0] == ch for path in fonts.values() for ch in ALPHABET]
        self.assertGreaterEqual(np.mean(right), 0.97)

    def test_three_candidates_best_first(self):
        cands = read_cell(hershey_cell("G", cv.FONT_HERSHEY_SIMPLEX))
        self.assertEqual(len(cands), 3)
        self.assertEqual(len({ch for ch, _ in cands}), 3)            # three different letters
        scores = [s for _, s in cands]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(-1.5 <= scores[2] <= scores[0] <= 1.0)

    def test_empty_cell(self):
        self.assertEqual(read_cell(np.full((CELL, CELL), 235, np.uint8))[0][0], "?")

    def test_geometric_descriptor(self):
        first = {ch: t for ch, t, *_ in reversed(TEMPLATES)}          # one template per letter
        self.assertEqual([holes(first[ch]) for ch in "COB"], [0, 1, 2])
        features = extract_features(first["O"])
        self.assertEqual(features.shape, (67,))
        self.assertTrue(np.isfinite(features).all())

    def test_i_and_j_with_bars(self):
        """The font of example_2 prints I and J with bars: its nine I were read as T."""
        img, truth = example("example_2.jpg")
        for scale in (.75, .4):
            with self.subTest(scale=scale):
                self.assertEqual(grid_accuracy(to_frame(img, scale), truth), (1.0, True))

    def test_clear_letters_of_the_sheet_decide_the_doubtful_ones(self):
        """Cell 5 shows shape B, but our fonts prefer A by a hair. Cells 0-1 are clear A and
        cells 2-3 clear B: compared with them, cell 5 is a B. Cell 4 stays an A."""
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(2, 64))
        shapes = np.stack([a, a, b, b, a, b]) + rng.normal(0, .1, (6, 64))
        pictures = np.repeat(np.float32(unit(shapes))[:, None], 3, axis=1)       # 3 equal shifts
        scores = np.float32([[.9, .5], [.9, .5], [.5, .9], [.5, .9], [.8, .795], [.8, .795]])
        self.assertEqual(use_own_letters(pictures, scores).argmax(axis=1).tolist(), [0, 0, 1, 1, 0, 1])

    def test_whole_synthetic_sheet(self):
        """One frame, read straight from the detected grid: 10x10 at least 99 % right,
        16x16 (cells ~25 px in the image) at least 97.5 %. Measured on 16x16: 99.6 % with
        OpenCV 4.x, 98.0 % with 5.x (other Hershey letter shapes, used for both the sheet and
        the templates). The last errors are left to voting over frames and the tolerant search."""
        for n, seed, need in ((10, 1, 0.99), (16, 2, 0.975)):
            with self.subTest(n=n):
                g = detect(sheet(n, angle=0, seed=seed))
                read = [[c[0][0] for c in row] for row in read_grid(g.warped)]
                truth = grid_letters(n, seed)
                right = np.mean([a == b for ra, rb in zip(read, truth) for a, b in zip(ra, rb)])
                self.assertGreaterEqual(right, need)

if __name__ == "__main__":
    unittest.main()
