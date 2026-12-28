"""Compare the T6 functions with OpenCV on the project images.

    python -m t6_scratch.compare          -> results/t6_compare.json, results/t6_compare.png

Images: the two example sheets and the team's phone photos (examples/Low-light Examples), at 1280 px like a camera
frame. RANSAC is also tested on GENERATED point pairs, because only there is the true
homography known. Every result says which data it comes from.
"""
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np

from ar_wordsearch.grid import CELL, detect
from ar_wordsearch.preprocess import ratio_ink
from ar_wordsearch.search import load_words, solve
from evaluate.common import load_truth
from tests.synth import LATTICE, camera_homography
from .homography import dlt, project_points, ransac
from .matching import match_ncc, match_ssd
from .morphology import closing, component_stats, connected_components, dilate, erode, opening
from .project_check import scratch_backend
from .warping import bilinear_sample, warp_perspective

OUT = "results"
WORDS = "examples/words.txt"
TRUTH = "examples/truth_example_1.txt"         # the photos show the example_1 sheet


def load_images():
    paths = ["examples/example_1.png", "examples/example_2.jpg"] + \
            [f"examples/Low-light Examples/{i}.jpg" for i in range(1, 15)]
    images = {}
    for path in paths:
        img = cv.imread(path)
        if img is None:
            print("missing, skipped:", path)
            continue
        s = min(1.0, 1280 / max(img.shape[:2]))
        images[os.path.basename(path)] = cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    return images


def grey(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def square(w, h):
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]])


def corner_gap(H1, H2, box):
    """Largest distance between the 4 box corners mapped by two homographies."""
    return float(np.linalg.norm(project_points(H1, box) - project_points(H2, box), axis=1).max())


def compare_homography(grids):
    """4 frame corners -> square: ours vs getPerspectiveTransform."""
    gaps = []
    for g in grids.values():
        box = square(g.cols * CELL, g.rows * CELL)
        gaps.append(corner_gap(np.linalg.inv(dlt(g.corners, box)),
                               np.linalg.inv(cv.getPerspectiveTransform(np.float32(g.corners), box)), box))
    return {"data": f"grid corners of {len(gaps)} project images", "max_corner_gap_px": max(gaps)}


def normalisation_study(trials=60):
    """DLT with and without coordinate normalisation: 20 pairs, 0.5 px noise."""
    rng, rows = np.random.default_rng(0), {}
    for name, low, high in (("points on the whole grid", (60, 110), (640, 690)),
                            ("points on 2x2 cells only", (540, 590), (640, 690))):
        box, errors = np.float64([low, (high[0], low[1]), high, (low[0], high[1])]), {True: [], False: []}
        for _ in range(trials):
            H = camera_homography(*rng.uniform(-30, 30, 2), rng.uniform(-180, 180))
            pts = rng.uniform(low, high, (20, 2))
            seen = project_points(H, pts) + rng.normal(0, 0.5, pts.shape)
            for flag in errors:
                errors[flag].append(corner_gap(dlt(pts, seen, flag), H, box))
        rows[name] = {label: {"median_px": float(np.median(errors[flag])), "p90_px": float(np.percentile(errors[flag], 90))}
                      for label, flag in (("normalised", True), ("not_normalised", False))}
    return {"data": f"GENERATED pairs, {trials} random poses, error at the corners of the area", "rows": rows}


def compare_ransac_generated(trials=30):
    """12 x 12 letter centres seen by a tilted camera, 0.5 px noise, a share of wrong pairs."""
    c = (np.arange(12) + .5) / 12
    pts = np.stack(np.meshgrid(60 + 580 * c, 110 + 580 * c), axis=-1).reshape(-1, 2)
    rng, rows = np.random.default_rng(6), []
    for share in (0.0, 0.2, 0.4, 0.6):
        errors = {"dlt_all_points": [], "our_ransac": [], "opencv_ransac": []}
        for trial in range(trials):
            H = camera_homography(*rng.uniform(-30, 30, 2), rng.uniform(-180, 180))
            seen = project_points(H, pts) + rng.normal(0, 0.5, pts.shape)
            bad = rng.permutation(len(pts))[:round(share * len(pts))]
            seen[bad] = rng.uniform((0, 0), (1280, 720), (len(bad), 2))
            fits = {"dlt_all_points": dlt(pts, seen), "our_ransac": ransac(pts, seen, 3.0, seed=trial)[0],
                    "opencv_ransac": cv.findHomography(pts, seen, cv.RANSAC, 3.0)[0]}
            for name, fit in fits.items():
                errors[name].append(corner_gap(fit, H, LATTICE))
        rows.append({"outliers": share, **{name: {"median_px": float(np.median(e)), "max_px": float(max(e))}
                                           for name, e in errors.items()}})
    return {"data": f"GENERATED pairs, {trials} random poses per row, error at the grid corners vs the true homography",
            "rows": rows}


def compare_ransac_photos(images, grids, results):
    """Real wrong pairs: ORB matches [L6 · cell 86] between example_1 and each photo of it.
    Reference: the grid corners that the project itself found in the photo. They come from the
    frame and the letters, not from ORB, so they are an independent check (not exact truth)."""
    orb, matcher = cv.ORB_create(3000), cv.BFMatcher(cv.NORM_HAMMING)
    key1, des1 = orb.detectAndCompute(grey(images["example_1.png"]), None)
    box, rows = square(10 * CELL, 10 * CELL), []
    start = project_points(grids["example_1.png"].H_inv, box)
    for name in grids:
        if name.startswith("example"):
            continue
        key2, des2 = orb.detectAndCompute(grey(images[name]), None)
        good = [p[0] for p in matcher.knnMatch(des1, des2, k=2)
                if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        # The letters repeat, so ORB sends many of them to the same spot of the photo. RANSAC (ours
        # and OpenCV's) then likes an H that shrinks the whole grid to that spot (seen on photos
        # 1 and 3). So keep only the best pair for every 5 px spot.
        best = {}
        for m in sorted(good, key=lambda m: m.distance):
            best.setdefault(tuple(np.rint(np.divide(key2[m.trainIdx].pt, 5))), m)
        good = list(best.values())
        if len(good) < 10:
            continue
        src = np.float64([key1[m.queryIdx].pt for m in good])
        dst = np.float64([key2[m.trainIdx].pt for m in good])
        ours, inliers = ransac(src, dst, 5.0, max_iters=5000)
        theirs, mask = cv.findHomography(src, dst, cv.RANSAC, 5.0, maxIters=5000)
        if ours is None or theirs is None:
            continue
        reference = np.roll(project_points(grids[name].H_inv, box), results[name][0], axis=0)

        def off(H):
            return float(np.linalg.norm(project_points(H, start) - reference, axis=1).max())
        rows.append({"photo": name, "pairs": len(good), "our_inliers": int(inliers.sum()),
                     "opencv_inliers": int(mask.sum()),
                     # the lecture asks for 10 inliers before it trusts a match [L6 · cell 86]
                     "enough_inliers": bool(min(inliers.sum(), mask.sum()) >= 10),
                     "our_corner_error_px": off(ours), "opencv_corner_error_px": off(theirs),
                     "our_vs_opencv_px": corner_gap(ours, theirs, start)})
    return {"data": "ORB matches example_1 -> real photos; corner error against the grid the project detected",
            "rows": rows}


def difference(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean": float(d.mean()), "max": int(d.max()), "within_1_percent": float(100 * (d <= 1).mean())}


def compare_warp(images, grids):
    """T2: photo -> square grid. T5: a coloured canvas -> photo."""
    rows = []
    for name, g in grids.items():
        photo, size = images[name], (g.cols * CELL, g.rows * CELL)
        straight = cv.warpPerspective(photo, g.H, size)
        back = (photo.shape[1], photo.shape[0])
        # OpenCV rounds source positions to 1/32 px; with the same rounding ours should agree
        x, y = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
        p = project_points(g.H_inv, np.c_[x.ravel(), y.ravel()]).reshape(*x.shape, 2)
        p = np.rint(p * 32) / 32
        rows.append({"image": name, "photo_to_grid": difference(warp_perspective(photo, g.H, size), straight),
                     "photo_to_grid_rounded_1_32": difference(bilinear_sample(photo, p[..., 0], p[..., 1]), straight),
                     "grid_to_photo": difference(warp_perspective(straight, g.H_inv, back),
                                                 cv.warpPerspective(straight, g.H_inv, back))})
    return {"data": f"{len(rows)} project images, grey levels 0-255", "rows": rows}


def compare_matching(grids):
    """Slide one letter cell of each rectified grid over that grid."""
    gaps, same = [], []
    for g in grids.values():
        for r, c in ((0, 0), (4, 5), (7, 2)):
            tpl = g.warped[r * CELL + 6:(r + 1) * CELL - 6, c * CELL + 6:(c + 1) * CELL - 6]
            ours, theirs = match_ncc(g.warped, tpl), cv.matchTemplate(g.warped, tpl, cv.TM_CCOEFF_NORMED)
            gaps.append(float(np.abs(ours - theirs).max()))
            same.append(bool(ours.argmax() == theirs.argmax()))
    return {"data": f"{len(gaps)} searches in {len(grids)} rectified grids", "max_score_gap": max(gaps),
            "same_best_position": f"{sum(same)}/{len(same)}"}


def compare_morphology(images, grids):
    """Ink masks of all images: count the pixels that differ; same blobs or not."""
    wrong, blobs, ok = dict.fromkeys(("erode", "dilate", "open", "close"), 0), 0, True
    kernels = [np.ones((3, 3), np.uint8), np.ones((5, 2), np.uint8),
               cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))]           # [L4 · cell 4]
    for name in images:
        ink = ratio_ink(grey(images[name]), 0.08, 8)
        for k in kernels:
            for op, a, b in (("erode", erode(ink, k), cv.erode(ink, k)),
                             ("dilate", dilate(ink, k), cv.dilate(ink, k)),
                             ("open", opening(ink, k), cv.morphologyEx(ink, cv.MORPH_OPEN, k)),
                             ("close", closing(ink, k), cv.morphologyEx(ink, cv.MORPH_CLOSE, k))):
                wrong[op] += int((a != b).sum())
        for connectivity in (4, 8):
            n, labels = connected_components(ink, connectivity)
            m, theirs = cv.connectedComponents(ink, connectivity=connectivity)
            # same blobs <=> every label of ours goes with exactly one label of theirs
            pairs = len(np.unique(labels.astype(np.int64) * m + theirs))
            ok, blobs = ok and n == m == pairs, blobs + n - 1
    return {"data": f"ink masks of {len(images)} project images, 3 kernels", "different_pixels": wrong,
            "blobs_compared": blobs, "all_blobs_identical": ok}


def light_test(images, grids, results):
    """Why NCC and not SSD: read letters by comparing grey cells with ONE grey picture of each
    letter, cut from the clean example_1. The same templates then read the photos."""
    truth = load_truth(TRUTH)
    clean = grids["example_1.png"].warped
    cut = {}
    for r, row in enumerate(truth):
        for c, ch in enumerate(row):
            cut.setdefault(ch, clean[r * CELL + 8:(r + 1) * CELL - 8, c * CELL + 8:(c + 1) * CELL - 8])
    names = list(cut)
    first = {ch: next((r, c) for r in range(10) for c in range(10) if truth[r][c] == ch) for ch in names}
    todo = [(r, c) for r in range(10) for c in range(10) if first[truth[r][c]] != (r, c)]

    def accuracy(warped):
        """The template may slide +-4 px, because the cells are not perfectly aligned."""
        right = np.zeros(2)
        for r, c in todo:
            cell = warped[r * CELL + 4:(r + 1) * CELL - 4, c * CELL + 4:(c + 1) * CELL - 4]
            high = names[int(np.argmax([match_ncc(cell, cut[ch]).max() for ch in names]))]
            low = names[int(np.argmin([match_ssd(cell, cut[ch]).min() for ch in names]))]
            right += (high == truth[r][c], low == truth[r][c])
        return {"ncc_percent": round(100 * right[0] / len(todo), 1),
                "ssd_percent": round(100 * right[1] / len(todo), 1)}

    f = clean.astype(float)
    ramp = np.linspace(1.0, 0.3, clean.shape[1])
    lights = {"unchanged": f, "darker: 0.4 I": 0.4 * f, "low contrast: 0.3 I + 100": 0.3 * f + 100,
              "shadow ramp 1.0 -> 0.3": f * ramp}
    rows = {name: accuracy(np.uint8(np.clip(v, 0, 255))) for name, v in lights.items()}
    photos = {}
    for name in ("1.jpg", "2.jpg", "4.jpg", "8.jpg", "11.jpg"):
        if name in grids and (grids[name].rows, grids[name].cols) == (10, 10):
            photos[name] = accuracy(np.rot90(grids[name].warped, -results[name][0]))
    return {"data": f"{len(todo)} cells, {len(names)} letters; same printed font in template and test, "
                    "so this compares NCC with SSD and is not the accuracy of the app",
            "example_1_changed_light": rows, "real_photos": photos}


def run_one(item):
    """detect + solve of the project on one image, with OpenCV and then on top of T6."""
    cv.setNumThreads(1)                        # several of these run side by side
    (name, img), words, truth = item, load_words(WORDS), load_truth(TRUTH)
    g = detect(img)
    with scratch_backend() as fake:
        g6 = detect(img)
        r6 = solve(g6.warped, words) if g6 else None
    row, result = {"image": name, "grid": bool(g), "grid_with_t6": bool(g6)}, None
    if g and g6:
        result = solve(g.warped, words)
        a, b = [["".join(cell[0][0] for cell in line) for line in r[1]] for r in (result, r6)]
        row["same_letters"] = sum(x == y for s, t in zip(a, b) for x, y in zip(s, t))
        row["cells"] = g.rows * g.cols
        row["same_words"] = result[2] == r6[2]
        if name != "example_2.jpg" and len(a) == 10:
            row["correct_opencv"], row["correct_t6"] = [
                sum(x == y for s, t in zip(m, truth) for x, y in zip(s, t)) for m in (a, b)]
        row["t6_calls"] = fake.calls
    return g, result, row


def run_project(images):
    """run_one for every image, in 3 processes. Nothing is timed here."""
    with ProcessPoolExecutor(3) as pool:
        done = dict(zip(images, pool.map(run_one, images.items())))
    grids = {name: g for name, (g, result, _) in done.items() if result}
    results = {name: result for name, (_, result, _) in done.items() if result}
    return grids, results, {"data": "single images, unchanged project code (detect + solve)",
                            "rows": [row for *_, row in done.values()]}


def speed(images, grids):
    """Median ms of 7 runs after a warm-up (the idea of time_it, [L6 · cell 3])."""
    def ms(fn):
        fn()
        t = []
        for _ in range(7):
            start = time.perf_counter()
            fn()
            t.append(time.perf_counter() - start)
        return round(1000 * float(np.median(t)), 3)

    g = grids["example_2.jpg"]
    photo = grey(images["example_2.jpg"])
    ink, size = ratio_ink(photo, 0.08, 8), (g.cols * CELL, g.rows * CELL)
    tpl, k = g.warped[6:42, 6:42], np.ones((3, 3), np.uint8)
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 500, (150, 2))
    dst = project_points(g.H_inv, src) + rng.normal(0, .5, src.shape)
    dst[:45] = rng.uniform(0, 900, (45, 2))
    box = square(*size)
    pairs = {
        "homography, 4 points": (lambda: dlt(g.corners, box),
                                 lambda: cv.getPerspectiveTransform(np.float32(g.corners), box)),
        "RANSAC, 150 pairs, 30 % wrong": (lambda: ransac(src, dst), lambda: cv.findHomography(src, dst, cv.RANSAC, 3.0)),
        f"warp to {size[0]}x{size[1]}": (lambda: warp_perspective(photo, g.H, size), lambda: cv.warpPerspective(photo, g.H, size)),
        "NCC, 36x36 letter in the grid": (lambda: match_ncc(g.warped, tpl),
                                         lambda: cv.matchTemplate(g.warped, tpl, cv.TM_CCOEFF_NORMED)),
        "erode 3x3, full photo": (lambda: erode(ink, k), lambda: cv.erode(ink, k)),
        "components + stats, full photo": (lambda: component_stats(*connected_components(ink)),
                                          lambda: cv.connectedComponentsWithStats(ink)),
    }
    return {"machine": f"{platform.machine()}, {os.cpu_count()} logical CPUs", "unit": "ms, median of 7",
            "rows": {name: {"t6_numpy": ms(a), "opencv": ms(b)} for name, (a, b) in pairs.items()}}


def picture(images, grids, path):
    """One figure: ours, OpenCV and the difference, for the warp, the NCC map and the blobs."""
    g = grids["example_2.jpg"]
    size = (g.cols * CELL, g.rows * CELL)
    photo = images["example_2.jpg"]
    a, b = warp_perspective(photo, g.H, size), cv.warpPerspective(photo, g.H, size)
    tpl = g.warped[6:42, 6:42]
    na, nb = match_ncc(g.warped, tpl), cv.matchTemplate(g.warped, tpl, cv.TM_CCOEFF_NORMED)
    ink = ratio_ink(g.warped, 0.15, 16)
    colours = np.random.default_rng(3).integers(60, 256, (5000, 3), np.uint8)
    colours[0] = 0
    la = connected_components(ink)[1]
    lb = cv.connectedComponents(ink)[1]
    # OpenCV may number the blobs differently: give each of its blobs the colour of ours
    same = np.zeros(lb.max() + 1, int)
    same[lb.ravel()] = la.ravel()

    def tile(img, text):
        img = cv.resize(img, (400, 400), interpolation=cv.INTER_AREA)
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR) if img.ndim == 2 else img
        bar = np.full((34, 400, 3), 255, np.uint8)
        cv.putText(bar, text, (8, 23), cv.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv.LINE_AA)
        return cv.copyMakeBorder(np.vstack([bar, img]), 3, 3, 3, 3, cv.BORDER_CONSTANT, value=(255, 255, 255))

    def shade(m):
        return np.uint8(np.clip((m + 1) * 127.5, 0, 255))

    def gap(d, gain):
        return np.uint8(np.clip(np.abs(d) * gain, 0, 255))

    rows = [
        [tile(a, "Warp: T6 (NumPy)"), tile(b, "Warp: OpenCV"),
         tile(gap(a.astype(float) - b, 50).max(axis=2), "Difference x 50")],
        [tile(shade(na), "NCC map of the first letter: T6"), tile(shade(nb), "NCC map: OpenCV"),
         tile(gap(na - nb, 1e5), "Difference x 100000")],
        [tile(colours[la], "Components: T6"), tile(colours[same[lb]], "Components: OpenCV"),
         tile(np.uint8(la != same[lb]) * 255, "Pixels in a different blob")]]
    cv.imwrite(path, np.vstack([np.hstack(r) for r in rows]))


def main():
    start, report = time.perf_counter(), {"opencv": cv.__version__, "numpy": np.__version__}
    images = load_images()
    grids, results, report["project_on_top_of_t6"] = run_project(images)
    steps = {"homography": (compare_homography, grids),
             "normalisation": (normalisation_study,),
             "ransac_generated": (compare_ransac_generated,),
             "ransac_photos": (compare_ransac_photos, images, grids, results),
             "warp": (compare_warp, images, grids),
             "matching": (compare_matching, grids),
             "morphology": (compare_morphology, images, grids),
             "ncc_vs_ssd": (light_test, images, grids, results)}
    with ProcessPoolExecutor(3) as pool:       # accuracy only: order and load do not matter
        jobs = {name: pool.submit(*step) for name, step in steps.items()}
        report.update({name: job.result() for name, job in jobs.items()})
    report["speed"] = speed(images, grids)     # alone, after everything else has finished
    print(json.dumps(report, indent=1))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "t6_compare.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    picture(images, grids, os.path.join(OUT, "t6_compare.png"))
    print(f"written to {OUT}/t6_compare.json and .png in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
