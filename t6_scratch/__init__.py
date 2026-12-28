"""T6: the core vision algorithms of the project rebuilt with NumPy only.

homography.py   DLT with coordinate normalisation, RANSAC   (cv.getPerspectiveTransform, cv.findHomography)
warping.py      inverse warping, bilinear interpolation     (cv.warpPerspective)
matching.py     normalized cross-correlation (NCC), SSD     (cv.matchTemplate)
morphology.py   erode, dilate, open, close, components      (cv.erode, cv.dilate, cv.connectedComponents)

These four files never import cv2 (tests/test_t6_scratch.py checks it). OpenCV is used only in
compare.py and project_check.py, to compare against it. The application does not use this package.
"""
