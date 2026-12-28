"""Make two 1280x720 test videos with known paper corners (dev only).

    python -m evaluate.make_videos            -> videos/synthetic.mp4, videos/example2.mp4 (+ .json)

synthetic.mp4: a synthetic 12x12 sheet. The true lattice corners of every frame are exact.
example2.mp4:  the provided photo example_2.jpg, moved by a known homography per frame. Its
               "true" corners are the corners of one careful detection on the still photo,
               moved by the same homography: a reference, not perfect ground truth.
Both videos: still part (for jitter), slow motion, a hand covering the grid, fast motion,
still again. Sensor noise is added to every frame.
"""
import json
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from ar_wordsearch.tracker import lattice_quad, refine
from tests.synth import sheet, true_quad

FPS, N = 30, 360
WORDS = ("CAMERA", "PIXEL", "KERNEL")

def motion(i):
    """(angle deg, tilt px, shift px, zoom factor) of frame i: the same script for both videos."""
    if i < 90 or i >= 300:                       # still
        return 0.0, 0.0, (0.0, 0.0), 1.0
    if i < 180:                                  # slow: rotate and tilt, 1-2 px per frame
        k = (i - 90) / 90
        return 12 * np.sin(np.pi * k), 30 * np.sin(np.pi * k), (40 * np.sin(np.pi * k), 0.0), 1.0
    if i < 240:                                  # still, hand moves in and out
        return 0.0, 0.0, (0.0, 0.0), 1.0
    k = (i - 240) / 60                           # fast: up to ~10 px per frame
    return 20 * np.sin(2 * np.pi * k), 0.0, (120 * np.sin(2 * np.pi * k), 25 * np.sin(4 * np.pi * k)), \
        1 + 0.12 * np.sin(2 * np.pi * k)

def hand(img, i, quad):
    """A skin-coloured ellipse that enters over the left of the grid (frames 180-239)."""
    if not 180 <= i < 240:
        return img
    k = (i - 180) / 60
    depth = np.sin(np.pi * k)                    # 0 -> 1 -> 0: in and out
    left = (quad[0] + quad[3]) / 2
    centre = left + (quad[1] - quad[0]) * (0.25 * depth - 0.1)
    out = img.copy()
    cv.ellipse(out, (int(centre[0]), int(centre[1])), (int(0.12 * np.linalg.norm(quad[1] - quad[0])),
               int(0.3 * np.linalg.norm(quad[3] - quad[0]))), 15, 0, 360, (120, 150, 205), -1, cv.LINE_AA)
    return out

def noisy(img, rng, sigma=3.0):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)

def write(path, frames_and_quads):
    out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
    truth = []
    for frame, quad in frames_and_quads:
        out.write(frame)
        truth.append(np.round(quad, 3).tolist())
    out.release()
    with open(path.replace(".mp4", ".json"), "w") as f:
        json.dump({"fps": FPS, "words": list(WORDS) if "synthetic" in path else None,
                   "true_lattice_corners": truth}, f)
    print("wrote", path, len(truth), "frames")

def synthetic(rng):
    for i in range(N):
        angle, tilt, shift, zoom = motion(i)
        args = dict(angle=angle, tilt=tilt, shift=shift, zoom=0.68 * zoom)
        quad = true_quad(**args)
        img = sheet(12, seed=0, words=WORDS, **args)
        yield noisy(hand(img, i, quad), rng), quad

def example2(rng, photo="examples/example_2.jpg"):
    img = cv.imread(photo)
    grid = detect(img)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    ref = refine(gray, lattice_quad(grid), grid.rows, grid.cols)   # reference corners
    h, w = img.shape[:2]
    for i in range(N):
        angle, tilt, shift, zoom = motion(i)
        # photo -> frame: rotate/zoom about the grid centre, shift, crop 1280x720
        c = ref.mean(axis=0)
        A = np.vstack([cv.getRotationMatrix2D((float(c[0]), float(c[1])), angle, 0.75 * zoom),
                       [0, 0, 1]])
        A[:2, 2] += np.float64([640 - c[0], 360 - c[1]]) + shift
        P = np.eye(3)
        P[2, 0] = tilt * 1e-6                     # a little perspective (tilt)
        M = P @ A
        frame = cv.warpPerspective(img, M, (1280, 720), borderMode=cv.BORDER_REFLECT)
        quad = cv.perspectiveTransform(ref.reshape(-1, 1, 2), M).reshape(4, 2)
        yield noisy(hand(frame, i, quad), rng), quad

def main():
    os.makedirs("videos", exist_ok=True)
    rng = np.random.default_rng(0)
    write("videos/synthetic.mp4", synthetic(rng))
    write("videos/example2.mp4", example2(rng))

if __name__ == "__main__":
    main()
