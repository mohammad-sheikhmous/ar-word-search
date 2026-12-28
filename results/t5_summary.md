# T5 drawing: measurements

`python -m evaluate.make_videos` makes the test videos, then `python -m evaluate.benchmark videos/<name>.mp4
--words <file>` and `python -m evaluate.smoothing` measure. Numbers: `t5_benchmark_*.json`, `t5_smoothing.json`.
Laptop: Intel i5-8265U.

## How the lines are drawn
* The lines are drawn once on a canvas in grid coordinates, and again only when a result changes. Every frame the
  canvas is projected with the homography of the paper.
* The canvas stores colour and opacity. The colour is multiplied by the opacity before warping, so the edges are
  smooth and have no dark border.
* The lines are half transparent and 0.6 of a cell wide: the letters stay readable. The first letter has a ring in
  B2; the numbers of the letters appear with key `b`.
* Every word has its own colour. When the list is longer than the 8 base colours, the next colour is the one
  furthest from all others in the Lab colour space.
* On bent paper the lines follow the surface that was fitted to the letters.
* The status bar moves to the top when it would hide the grid. Arabic words are shown with joined letters. "Not
  found" is shown only after the sheet was read.

## Test videos (generated, 1280×720, 360 frames)
| video | content | true corners |
|---|---|---|
| synthetic.mp4 | 12×12 sheet: still, slow turn and tilt, hand, fast motion, still; sensor noise | exact |
| example2.mp4 | the photo `example_2.jpg` with the same motion and hand | one careful detection, moved by the known homography |

## Time
| video | loop median | p95 | read | track | draw |
|---|---|---|---|---|---|
| synthetic | 20.7 ms | 29.4 | 3.0 | 11.2 | 6.1 |
| example2 | 20.7 ms | 26.7 | 2.9 | 11.6 | 6.1 |

That is 48 frames per second without a window. In the real window, recorded 1280×720 clips ran at 28–35 frames per
second. **The rate with a live camera still has to be measured**; the program saves it in `last_run.json`.

## Accuracy of the lines
Largest distance between the 4 drawn corners of the grid and the true ones, in TRACK:

| video | all frames, median / p95 | still | fast motion, median / p95 |
|---|---|---|---|
| synthetic | 0.78 / 1.42 px | 0.76 | 1.00 / 1.75 |
| example2 | 0.52 / 1.06 px | 0.09 | 0.71 / 1.04 |

The 0.76 px on the still synthetic sheet is a constant offset, not jitter: the grid is fitted to the letters, and
the generator prints them at whole pixels.

## Smoothing
`new = old + a · (measured − old)` with `a = min(1, 0.25 + move / 6 px)`: a still paper is smoothed, a fast one is
followed at once. The generated videos have almost no jitter, so noise was added to the corners (example2):

| added noise | jitter while still, off / on | error in all frames, off / on |
|---|---|---|
| 0 | 0.012 / 0.011 px | 0.17 / 0.52 px |
| 0.3 px | 0.30 / 0.14 | 0.71 / 0.64 |
| 0.6 px | 0.59 / 0.35 | 1.26 / 0.92 |

With noise the jitter falls by half and the error too. Without noise the lines lag by about 0.35 px in slow motion.

## Hand over the paper
A cell that no longer looks like the paper is hidden, after 2 frames that agree. Lines are cut at cell borders. In
`tests/test_overlay.py` a hand over 22 % of the grid gets no line pixel.
