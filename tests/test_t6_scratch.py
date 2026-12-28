"""T6: the NumPy-only algorithms, checked by hand-made cases and against OpenCV.
OpenCV is used here only as the reference; the T6 modules themselves never import it."""
import ast
import os
import unittest

import cv2 as cv
import numpy as np

from ar_wordsearch.grid import CELL, detect
from ar_wordsearch.preprocess import ratio_ink
from ar_wordsearch.search import solve
from ar_wordsearch.tracker import TRACK, Tracker
from t6_scratch.homography import dlt, iterations_needed, project_points, ransac
from t6_scratch.matching import best_match, match_ncc, match_ssd, ncc, ssd
from t6_scratch.morphology import closing, component_stats, connected_components, dilate, erode, opening
from t6_scratch.project_check import scratch_backend
from t6_scratch.warping import bilinear_sample, warp_perspective
from tests.synth import LATTICE, camera_homography, paper_to_image, sheet

ROOT = os.path.join(os.path.dirname(__file__), "..")
QUAD = np.float32([[440, 128], [900, 195], [848, 685], [352, 606]])     # the grid of example_2
BOX = np.float32([[0, 0], [576, 0], [576, 576], [0, 576]])
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]


def example(name="example_2.jpg", mode=cv.IMREAD_GRAYSCALE):
    return cv.imread(os.path.join(ROOT, "examples", name), mode)


def cells_of(warped):
    turn, cells, found = solve(warped, WORDS)
    return turn, [[c[0][0] for c in row] for row in cells], found


class TestRules(unittest.TestCase):
    def test_modules_use_numpy_only(self):
        for name in ("homography", "warping", "matching", "morphology"):
            with open(os.path.join(ROOT, "t6_scratch", name + ".py"), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            used = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
                   {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            self.assertEqual(used, {"numpy"}, name)


class TestHomography(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.H = camera_homography(25, -20, 40)
        self.pts = self.rng.uniform((60, 110), (640, 690), (100, 2))

    def error(self, H):
        return np.linalg.norm(project_points(H, LATTICE) - project_points(self.H, LATTICE), axis=1).max()

    def test_four_points_like_opencv(self):
        np.testing.assert_allclose(dlt(QUAD, BOX), cv.getPerspectiveTransform(QUAD, BOX), atol=1e-6)
        np.testing.assert_allclose(project_points(dlt(QUAD, BOX), QUAD), BOX, atol=1e-6)

    def test_many_points(self):
        self.assertLess(self.error(dlt(self.pts, project_points(self.H, self.pts))), 1e-6)
        noisy = project_points(self.H, self.pts) + self.rng.normal(0, 0.5, self.pts.shape)
        self.assertLess(self.error(dlt(self.pts, noisy)), 1.0)

    def test_normalisation_helps_on_a_small_patch(self):
        """Noisy points on 2 x 2 cells only: the fit is clearly better with normalisation.
        (On points spread over the whole grid both are about equal: results/t6_summary.md.)"""
        low, high = (540, 590), (640, 690)
        corners, errors = np.float64([low, (640, 590), high, (540, 690)]), {True: [], False: []}
        for _ in range(40):
            pts = self.rng.uniform(low, high, (20, 2))
            seen = project_points(self.H, pts) + self.rng.normal(0, 0.5, pts.shape)
            for flag in errors:
                off = project_points(dlt(pts, seen, flag), corners) - project_points(self.H, corners)
                errors[flag].append(np.linalg.norm(off, axis=1).max())
        self.assertLess(np.median(errors[True]), 0.7 * np.median(errors[False]))

    def test_degenerate_points(self):
        line = np.float64([[0, 0], [1, 1], [2, 2], [3, 3]])
        three_on_a_line = np.float64([[0, 0], [1, 0], [2, 0], [0, 5]])
        self.assertIsNone(dlt(line, BOX))
        self.assertIsNone(dlt(three_on_a_line, BOX))
        self.assertIsNone(dlt(np.ones((4, 2)), BOX))
        with self.assertRaises(ValueError):
            dlt(QUAD[:3], BOX[:3])

    def test_ransac_ignores_outliers(self):
        for share in (0.0, 0.3, 0.6):
            with self.subTest(outliers=share):
                seen = project_points(self.H, self.pts) + self.rng.normal(0, 0.5, self.pts.shape)
                bad = np.arange(100) < 100 * share
                seen[bad] = self.rng.uniform((0, 0), (1280, 720), (bad.sum(), 2))
                H, inliers = ransac(self.pts, seen)
                self.assertLess(self.error(H), 1.5)
                self.assertGreaterEqual(inliers[~bad].mean(), 0.98)
                self.assertLessEqual(inliers[bad].sum(), 2)
                if share:
                    self.assertGreater(self.error(dlt(self.pts, seen)), 20)       # DLT alone fails

    def test_ransac_special_cases(self):
        seen = project_points(self.H, self.pts)
        np.testing.assert_array_equal(ransac(self.pts, seen)[0], ransac(self.pts, seen)[0])  # repeatable
        mirrored = seen * (-1, 1) + (1280, 0)                                    # --mirror webcam
        self.assertTrue(ransac(self.pts, mirrored)[1].all())
        self.assertIsNotNone(ransac(QUAD, BOX)[0])                               # exactly 4 pairs
        H, inliers = ransac(QUAD[:3], BOX[:3])
        self.assertIsNone(H)
        self.assertFalse(inliers.any())
        self.assertIsNone(ransac(np.ones((20, 2)), np.ones((20, 2)))[0])         # one repeated point

    def test_iterations_formula(self):
        self.assertEqual(iterations_needed(1.0, .99), 1)
        self.assertEqual(iterations_needed(0.5, .99), 72)                        # the textbook value


class TestWarping(unittest.TestCase):
    def test_bilinear_by_hand(self):
        img = np.uint8([[0, 100], [200, 40]])
        x, y = np.float64([[0, 1, .5, .5, .25]]), np.float64([[0, 1, 0, .5, .5]])
        # .25, .5: 0.5 * (0.75 * 0 + 0.25 * 100) + 0.5 * (0.75 * 200 + 0.25 * 40) = 92.5 -> 92
        np.testing.assert_array_equal(bilinear_sample(img, x, y), [[0, 40, 50, 85, 92]])

    def test_border(self):
        img = np.full((3, 3), 200, np.uint8)
        x = np.float64([[-1, -.5, 2.5, 3, 1e12, np.nan]])
        np.testing.assert_array_equal(bilinear_sample(img, x, np.ones_like(x), 100), [[100, 150, 150, 100, 100, 100]])

    def test_identity_and_shift(self):
        img = example()
        h, w = img.shape
        np.testing.assert_array_equal(warp_perspective(img, np.eye(3), (w, h)), img)
        moved = warp_perspective(img, np.float64([[1, 0, 7], [0, 1, 4], [0, 0, 1]]), (w, h))
        np.testing.assert_array_equal(moved[4:, 7:], img[:-4, :-7])
        self.assertFalse(moved[:4].any() or moved[:, :7].any())

    def test_like_opencv_on_the_example(self):
        """Grey and colour, photo -> grid and grid -> photo. OpenCV rounds positions to 1/32 px,
        so a few pixels at sharp edges differ by some grey levels."""
        H = dlt(QUAD, BOX)
        for mode in (cv.IMREAD_GRAYSCALE, cv.IMREAD_COLOR):
            img = example(mode=mode)
            for M, size in ((H, (576, 576)), (np.linalg.inv(H), (1280, 960))):
                with self.subTest(channels=img.ndim, size=size):
                    d = np.abs(warp_perspective(img, M, size).astype(int) - cv.warpPerspective(img, M, size))
                    self.assertLess(d.mean(), 0.3)
                    self.assertGreater((d <= 1).mean(), 0.98)
                    self.assertLessEqual(d.max(), 8)


class TestMatching(unittest.TestCase):
    def test_ncc_ignores_light_but_ssd_does_not(self):
        a = example()[300:340, 500:540].astype(float)
        self.assertAlmostEqual(ncc(a, a), 1)
        self.assertAlmostEqual(ncc(a, 0.4 * a + 60), 1)              # darker, less contrast
        self.assertAlmostEqual(ncc(a, 255 - a), -1)                  # negative
        self.assertEqual(ncc(a, np.full(a.shape, 90.)), 0)           # flat
        self.assertEqual(ssd(a, a), 0)
        self.assertGreater(ssd(a, 0.4 * a + 60), 1e5)

    def test_map_equals_the_formula(self):
        rng = np.random.default_rng(1)
        img, tpl = rng.integers(0, 256, (20, 25), np.uint8), rng.integers(0, 256, (6, 5), np.uint8)
        windows = [[img[y:y + 6, x:x + 5] for x in range(21)] for y in range(15)]
        np.testing.assert_allclose(match_ncc(img, tpl), [[ncc(w, tpl) for w in r] for r in windows], atol=1e-9)
        np.testing.assert_allclose(match_ssd(img, tpl), [[ssd(w, tpl) for w in r] for r in windows], rtol=1e-9)

    def test_like_opencv_on_the_example(self):
        img = example()
        for y, x in ((300, 500), (200, 700), (450, 600)):
            tpl = img[y:y + 40, x:x + 36]
            ours, theirs = match_ncc(img, tpl), cv.matchTemplate(img, tpl, cv.TM_CCOEFF_NORMED)
            self.assertEqual(ours.shape, theirs.shape)
            self.assertLess(np.abs(ours - theirs).max(), 0.01)
            self.assertEqual(best_match(ours)[0], (x, y))
            self.assertAlmostEqual(best_match(ours)[1], 1)
            theirs = cv.matchTemplate(img, tpl, cv.TM_SQDIFF)
            self.assertLess(np.abs(match_ssd(img, tpl) - theirs).max() / theirs.max(), 1e-4)

    def test_flat_and_wrong_input(self):
        tpl = np.uint8([[0, 9], [9, 0]])
        self.assertFalse(match_ncc(np.full((9, 9), 77, np.uint8), tpl).any())
        self.assertFalse(match_ncc(np.arange(81).reshape(9, 9), np.ones((3, 3))).any())
        with self.assertRaises(ValueError):
            match_ncc(tpl, np.ones((3, 3)))


class TestMorphology(unittest.TestCase):
    KERNELS = [None, np.ones((5, 5), np.uint8), np.ones((4, 2), np.uint8),
               cv.getStructuringElement(cv.MORPH_CROSS, (5, 5)),
               np.uint8([[1, 1, 0], [0, 1, 0], [0, 0, 0]])]

    def test_by_hand(self):
        dot = np.zeros((5, 5), np.uint8)
        dot[2, 2] = 255
        block = np.zeros((5, 5), np.uint8)
        block[1:4, 1:4] = 255
        np.testing.assert_array_equal(dilate(dot), block)
        np.testing.assert_array_equal(erode(block), dot)
        self.assertFalse(opening(dot).any())                          # a speck disappears
        np.testing.assert_array_equal(closing(255 - dot), np.full((5, 5), 255))     # a hole is filled

    def test_like_opencv(self):
        """Exactly equal, for binary ink and for grey images, also with uneven kernels."""
        grey = example()
        for img in (grey, ratio_ink(grey, .08, 8)):
            before = img.copy()
            for i, k in enumerate(self.KERNELS):
                full = np.ones((3, 3), np.uint8) if k is None else k
                with self.subTest(kernel=i):
                    np.testing.assert_array_equal(erode(img, k), cv.erode(img, full))
                    np.testing.assert_array_equal(dilate(img, k, 2), cv.dilate(img, full, iterations=2))
                    np.testing.assert_array_equal(opening(img, k), cv.morphologyEx(img, cv.MORPH_OPEN, full))
                    np.testing.assert_array_equal(closing(img, k), cv.morphologyEx(img, cv.MORPH_CLOSE, full))
            np.testing.assert_array_equal(img, before)                # the input is not changed

    def test_laws_of_the_lecture(self):
        ink = ratio_ink(example(), .08, 8)
        np.testing.assert_array_equal(erode(ink), 255 - dilate(255 - ink))          # duality
        np.testing.assert_array_equal(opening(opening(ink)), opening(ink))          # idempotent
        np.testing.assert_array_equal(closing(closing(ink)), closing(ink))


class TestComponents(unittest.TestCase):
    def test_shapes(self):
        rows = ["#..#..#",
                "#..#...",
                "####..#",
                ".....#."]
        img = np.uint8([[255 * (c == "#") for c in r] for r in rows])
        n, labels = connected_components(img)                         # U, dot, diagonal pair
        self.assertEqual(n, 4)
        self.assertEqual(labels[0].tolist(), [1, 0, 0, 1, 0, 0, 2])   # both arms of the U: one blob
        self.assertEqual(labels[2, 6], labels[3, 5])
        self.assertEqual(connected_components(img, 4)[0], 5)          # diagonal pair splits
        with self.assertRaises(ValueError):
            connected_components(img, 6)

    def check(self, img):
        for connectivity in (4, 8):
            n, labels = connected_components(img, connectivity)
            m, theirs, stats, centres = cv.connectedComponentsWithStats(img, connectivity=connectivity)
            self.assertEqual(n, m)
            # the same blobs, whatever their numbers: each of our labels meets one of theirs
            pairs = np.unique(np.c_[labels.ravel(), theirs.ravel()], axis=0)
            seen = pairs[:, 0]
            self.assertEqual(len(pairs), len(np.unique(seen)))
            self.assertEqual(len(pairs), len(np.unique(pairs[:, 1])))
            ours = component_stats(n, labels)
            np.testing.assert_array_equal(ours[0][seen], stats[pairs[:, 1]])
            np.testing.assert_allclose(ours[1][seen], centres[pairs[:, 1]], atol=1e-6)

    def test_like_opencv(self):
        rng = np.random.default_rng(2)
        for density in (0.1, 0.4, 0.6, 0.9):
            self.check(np.uint8(rng.random((90, 121)) < density) * 255)
        self.check(ratio_ink(example(), .08, 8))

    def test_empty_full_and_one_pixel(self):
        for img in (np.zeros((5, 7), np.uint8), np.full((5, 7), 255, np.uint8), np.uint8([[1]])):
            n, labels = connected_components(img)
            self.assertEqual(n, 1 + bool(img.any()))
            np.testing.assert_array_equal(labels, img != 0)


class TestProjectOnTopOfT6(unittest.TestCase):
    """The unchanged project code gives the same answers when it runs on the T6 functions."""

    def test_examples_read_the_same(self):
        for name in ("example_1.png", "example_2.jpg"):
            with self.subTest(name):
                img = example(name, cv.IMREAD_COLOR)
                normal = cells_of(detect(img).warped)
                with scratch_backend() as fake:
                    ours = cells_of(detect(img).warped)
                self.assertEqual(ours, normal)
                for call in ("getPerspectiveTransform", "warpPerspective", "connectedComponentsWithStats"):
                    self.assertGreater(fake.calls[call], 0)

    def test_tracker(self):
        """T4 on T6: lock, read and follow a slowly turning sheet (RANSAC in every frame)."""
        frames = [sheet(8, angle=a, words=WORDS[:3]) for a in [10] * 8 + [11, 12, 13, 14]]
        with scratch_backend() as fake:
            t = Tracker(WORDS[:3], threaded=False)
            for frame in frames:
                t.update(frame)
        self.assertEqual(t.state, TRACK)
        self.assertTrue(all(t.found.values()))
        self.assertGreater(fake.calls["findHomography"], 3)
        true = project_points(paper_to_image(14), LATTICE)
        self.assertLess(np.linalg.norm(t.quad - true, axis=1).max(), 0.15 * CELL)


if __name__ == "__main__":
    unittest.main()
