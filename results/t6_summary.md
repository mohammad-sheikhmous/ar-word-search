# T6: core vision algorithms from scratch (NumPy only)

T6 is optional and separate from the application (brief, page 6). The app still uses OpenCV; the application does not import it.

| Module | File | What we built | Replaces |
|---|---|---|---|
| Homography | `t6_scratch/homography.py` | DLT with coordinate normalisation; RANSAC | `getPerspectiveTransform`, `findHomography` |
| Inverse warping | `t6_scratch/warping.py` | inverse mapping + bilinear interpolation, no loop over pixels | `warpPerspective` |
| Template matching | `t6_scratch/matching.py` | NCC (and SSD, to compare) | `matchTemplate` |
| Morphology and components | `t6_scratch/morphology.py` | erode, dilate, open, close, connected components + stats | `erode`, `dilate`, `morphologyEx`, `connectedComponentsWithStats` |

These four files import only `numpy` (a unit test checks it). `compare.py` and `project_check.py` use OpenCV, but only as the reference.

```powershell
python -m unittest tests.test_t6_scratch -v
python -m t6_scratch.compare
```

The first runs 24 tests. The second (about 40 s) writes `results/t6_compare.json` (all numbers below) and `results/t6_compare.png` (ours / OpenCV / difference).

## 1. Results against OpenCV

Images: the 2 example sheets and the 14 phone photos in `examples/Low-light Examples/`, at 1280 px. The grid is found in all 16.

| What | Accepted difference | Measured |
|---|---|---|
| Homography from 4 corners (16 images) | 0.001 px | 0.000001 px |
| Warp, photo -> grid and grid -> photo (16 images) | mean 0.3 grey levels | mean at most 0.0004, max 1 (of 255) |
| Photo -> grid, positions rounded to 1/32 px | mean 0.3 grey levels | mean at most 0.11, max 4 |
| NCC map (48 searches) | 0.01 | 0.008 at most, best position the same 48/48 |
| Erode, dilate, open, close (16 images, 3 kernels) | 0 pixels | 0 pixels |
| Connected components (274 756 blobs, 4 and 8 neighbours) | the same blobs | all the same |

Why it is not exactly zero:
* **Warp:** OpenCV 5 calculates the exact source position, like we do; the last grey level is rounding. OpenCV 4 rounds every position to 1/32 of a pixel to be fast, so there the rounded version fits better.
* **NCC:** the largest gap is in an almost blank window. There our value equals the written formula to 8 digits; OpenCV calculates with 32-bit numbers.

### The whole project on top of T6
`project_check.py` runs the unchanged project code (detect + read + search), with these OpenCV calls replaced by ours.

* **1644 of 1644 letters and all the words are the same** as with OpenCV, on the 16 images.
* Against the truth file: 1497 of 1500 letters right, the same with both (example_1 and the 14 photos of that same sheet; the 3 errors are in photo 6, where a frame corner is out of view). This is not a general real-world accuracy.
* A unit test also runs the tracker (T4) on our RANSAC and warp: it locks, reads and follows a turning generated sheet.

### RANSAC
Generated pairs: 144 letter centres, 0.5 px noise, 30 random poses per row. Error = worst grid corner against the true homography, median (max):

| Wrong pairs | DLT on all pairs | Our RANSAC | OpenCV RANSAC |
|---|---|---|---|
| 0 % | 0.32 (0.64) px | 0.32 (0.64) px | 0.32 (0.92) px |
| 20 % | 1565 px | 0.34 (0.72) px | 0.36 (0.79) px |
| 40 % | 1427 px | 0.41 (0.67) px | 0.39 (0.66) px |
| 60 % | 1588 px | 0.55 (0.89) px | 0.52 (0.90) px |

Real photos: ORB matches from example_1 to the 14 photos, where only 21-54 % of the pairs agree with the result. Corner error against the grid that the project detects (a reference, not exact truth): ours median 9.2 px, worst 17.4; OpenCV median 9.6, worst 30.3. Much of this error is shared: ORB positions are rough and some sheets are bent.

Two problems found and solved here:
1. **Too few good samples.** On photos 4 and 14 the first version gave a wrong pose in 4 of 6 runs. Now a sample is dropped before the SVD if some of its triangles change turning direction, which a real view of the paper cannot do. After that: 6 of 6 runs right on both.
2. **Many matches to one spot.** The letters repeat, so ORB sent many of them to the same place in the photo. On photos 1 and 3 both RANSACs then shrank the grid to a point. Keeping one pair per 5 px spot solved it. This is a good reason why the app tracks with Lucas-Kanade and not with ORB.

### NCC or SSD? (experiment for the theory question)
Letters read by comparing grey cells with one grey picture of each letter, cut from example_1. 76 cells, 24 letters. Template and test show the same printed font, so this compares the two scores; it is not the accuracy of the app.

| Light | NCC | SSD |
|---|---|---|
| example_1 unchanged | 100 % | 100 % |
| darker (0.4 I) | 100 % | 36.8 % |
| lower contrast (0.3 I + 100) | 100 % | 100 % |
| shadow ramp (1.0 -> 0.3) | 100 % | 78.9 % |
| real photos 1 / 2 / 4 / 8 | 100 % on each | 19.7 / 17.1 / 28.9 / 23.7 % |
| real photo 11 | 100 % | 100 % |

SSD does not always fail, but in 4 of these 5 real photos it does.

### Time (median of 7, Intel i5-8265U)
| | T6 | OpenCV |
|---|---|---|
| homography, 4 points | 0.43 ms | 0.013 ms |
| RANSAC, 150 pairs, 30 % wrong | 12 ms | 1.2 ms |
| warp to 576x576 | 76 ms | 0.4 ms |
| NCC, 36x36 letter in the grid | 64 ms | 10 ms |
| erode 3x3, full photo | 2.1 ms | 0.7 ms |
| components + stats, full photo | 126 ms | 11 ms |

OpenCV is 3 to 190 times faster (compiled code, several threads). That is why the live app keeps OpenCV.

## 2. How each algorithm works

**DLT.** `u = (h1 x + h2 y + h3) / (h7 x + h8 y + h9)`. Multiplying by the denominator makes it linear in h. Each pair gives 2 equations, all together `A h = 0`. The answer is the singular vector of A with the smallest singular value (SVD). First both point sets are moved to centre (0, 0) and mean distance sqrt(2); at the end this is undone: `H = inv(T_dst) @ H_n @ T_src`.

**RANSAC.** Pick 4 pairs -> H -> count the pairs with an error under 3 px -> keep the best H -> at the end fit again to all its inliers. Number of samples: `N = log(1 - p) / log(1 - w^4)`, with w = share of good pairs. For p = 0.995: w = 0.7 needs 20, w = 0.4 needs 205.

**Inverse warping.** For every output pixel, `H^-1` gives its position in the source. That is between 4 pixels, so their values are mixed by distance (bilinear). All pixels are computed at once with arrays. A ring of border pixels around the image removes the special cases at the edge.

**NCC.** Subtract the means, multiply, divide by the two lengths. For the full map: the top part comes from the FFT (correlation = product in the frequency domain), and the mean and energy of each window from integral images (4 look-ups per window).

**Morphology.** Erode = minimum under the kernel, dilate = maximum. We shift the whole image once per kernel cell and combine the copies.

**Connected components.** Two passes on *runs* (horizontal white stretches): find the runs of each row, join runs that touch in neighbouring rows with union-find, then give every pixel the number of its run. The Python loop goes over runs, not over pixels.

## 3. Short answers to theory questions

1. **Why does NCC tolerate light changes better than SSD?** A light change is about `I' = a I + b`. NCC subtracts the mean, which removes b, and divides by the length, which removes a (a > 0), so the score does not change. SSD compares the raw values: a darker copy of the *right* letter can be further away than a *wrong* letter.
2. **When does NCC fail?** With rotation, scale or a different font; when the light changes strongly inside one window; and in flat windows (0/0, we return 0). It also always has a best place, even when the object is absent, so check the score.
3. **Why 4 points?** H has 9 numbers but the scale is free: 8 unknowns, and each pair gives 2 equations. No 3 of the 4 points may lie on one line.
4. **Why normalise the coordinates?** Without it, A mixes numbers near 1 with numbers near 1 000 000. Normalisation lowers its condition number from about 2 500 000 to about 3. Measured: with points over the whole grid the error is about equal (0.98 and 0.95 px); with points on a small patch it is much better (0.88 instead of 3.25 px).
5. **Why RANSAC and not DLT on all pairs?** Least squares squares the errors, so a few wrong pairs dominate. See the 20 % row above.
6. **Why inverse and not forward warping?** Forward warping leaves holes where the image is stretched and writes twice where it shrinks. Inverse warping gives every output pixel exactly one value.
7. **Bilinear or nearest neighbour?** Nearest is faster but makes letter edges jagged. Bilinear is smoother and slightly blurs.
8. **Is erosion the inverse of dilation?** No. It is dilation of the background: `erode(A) = not dilate(not A)` (true for our symmetric 3x3 kernel; tested). Opening removes specks, closing fills holes, and repeating them changes nothing (tested).
9. **4 or 8 neighbours?** 8 keeps thin diagonal strokes (N, X, Z) in one piece; 4 can break them. The project uses 8.
10. **Is NCC the same as `TM_CCORR_NORMED`?** No. That one does not subtract the mean, so bright areas score high. Ours is `TM_CCOEFF_NORMED`.

## 4. What came from the lectures

| Used | Source |
|---|---|
| Homography: 8 degrees of freedom, 4 pairs, warp | [L2/3 · cell 8, 12]; Transformations slides (projective transformation and its inverse) |
| Matches + ratio test + RANSAC, at least 10 inliers | [L6 · cell 86] |
| Interpolation methods | [L5 · cell 3-4]; Image Interpolation slides |
| `TM_CCOEFF_NORMED`, brightness, "always returns a best place" | [L6 · cell 72, 76, 81-82] |
| Erode = AND, dilate = OR, open/close, duality, idempotence | [L2/3 · cell 35-49]; Morphological Operations slides |
| FFT; cross-shaped kernel | [L4 · cell 14]; [L4 · cell 4] |
| Timing with a warm-up and a median | [L6 · cell 3] |

**Not in the lectures** (standard methods): DLT and its normalisation, the inside of RANSAC, integral images, connected components with union-find. Learn these well before the discussion.

## 5. Limits
* Slower than OpenCV, so not meant for live video.
* NCC works on grey images only, as in the letter reader.
* RANSAC allows 2000 samples by default, like OpenCV. With under about 20 % good pairs, raise `max_iters`.
* OpenCV improves the final H once more (Levenberg-Marquardt); we stop at the DLT fit. The table above shows no clear loss.
* The photos all show one sheet (example_1).

## 6. Text for `AI_LOG.md` (check it, change it, then paste it yourselves)
| Task | AI help (Claude) | Accepted | Rejected / changed | Checked by (student) |
|---|---|---|---|---|
| T6 from scratch | wrote `t6_scratch/`, `tests/test_t6_scratch.py`, the comparison with OpenCV and `results/t6_summary.md` | NumPy-only DLT, RANSAC, warping, NCC, morphology, components; triangle check in RANSAC (photos 4 and 14: 2/6 -> 6/6 runs right) | refitting inside the RANSAC loop (no gain); the claim that normalisation always lowers the error (true only for points on a small patch) | |
