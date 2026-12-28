"""Run the UNCHANGED project code on top of the T6 functions (only for comparison).

`with scratch_backend():` replaces the name `cv` inside the project modules, for the length of
the block, with an object that answers the calls below with our NumPy versions and passes every
other call (cvtColor, findContours, ...) on to OpenCV. No project file is edited."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import cv2 as cv
import numpy as np

from ar_wordsearch import bent, grid, letters, overlay, preprocess, sheet_reader, tracker
from . import homography, morphology, warping


class ScratchCV:
    def __init__(self):
        self.calls = {}                        # proof that our versions really ran

    def __getattr__(self, name):               # everything we did not rebuild
        return getattr(cv, name)

    def _count(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1

    def getPerspectiveTransform(self, src, dst):
        self._count("getPerspectiveTransform")
        return homography.dlt(src, dst)

    def findHomography(self, src, dst, method=0, threshold=3.0):
        self._count("findHomography")
        if method == cv.RANSAC:
            H, inliers = homography.ransac(src, dst, threshold)
        else:
            H, inliers = homography.dlt(src, dst), np.ones(len(src), bool)
        return H, np.uint8(inliers).reshape(-1, 1)

    def perspectiveTransform(self, pts, H):
        self._count("perspectiveTransform")
        return homography.project_points(H, pts).reshape(np.shape(pts)).astype(np.float32)

    def warpPerspective(self, img, H, size, flags=cv.INTER_LINEAR):
        # ours is always bilinear, also where the project asks for cubic interpolation
        self._count("warpPerspective")
        return warping.warp_perspective(img, H, size)

    def dilate(self, img, kernel, dst=None):
        self._count("dilate")
        out = morphology.dilate(img, kernel)
        if dst is not None:
            dst[...] = out
        return out

    def connectedComponentsWithStats(self, img):
        self._count("connectedComponentsWithStats")
        count, labels = morphology.connected_components(img)
        return (count, labels, *morphology.component_stats(count, labels))


@contextmanager
def scratch_backend():
    fake = ScratchCV()
    modules = (bent, grid, letters, overlay, preprocess, sheet_reader, tracker)
    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "cv", fake))
        yield fake
