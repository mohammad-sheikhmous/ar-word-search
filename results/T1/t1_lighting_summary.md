# T1 uneven light

`python -m evaluate.T1.lighting` → `t1_lighting.json`, picture `t1_shadow_example.png`. Shadow model: the light falls
from 100 % (right) to 1 − s (left), plus the soft shadow of a hand.

## 1. Ink mask in a shadow
Overlap (IoU) with the ink of the evenly lit sheet, inside the grid. The reference is the adaptive mask, so compare
how much each method **drops** from shadow 0.

| sheet | Otsu, s = 0 / 0.5 / 0.75 | adaptive (31 px, C = 10) | ours: ratio to the surroundings |
|---|---|---|---|
| synthetic | 0.80 / 0.67 / 0.76 | 1.00 / 0.99 / 0.97 | 0.97 / 0.97 / 0.97 |
| example_1 | 0.91 / **0.10** / **0.10** | 1.00 / 0.99 / 0.98 | 0.97 / 0.97 / 0.97 |
| example_2 | 0.82 / 0.58 / 0.56 | 1.00 / 0.97 / 0.93 | 0.95 / 0.95 / 0.95 |

Otsu uses one threshold for the whole grid: with a shadow the dark part of the paper becomes "ink". The ratio
threshold (`preprocess.ratio_ink`) asks whether a pixel is, for example, 15 % darker than its surroundings. A shadow
multiplies both, so the answer does not change, and the mask does not drop at all.

## 2. Does a normalisation of the frame help?
Letters read in one frame, s = 0 / 0.5 / 0.75 / 0.9:

* No normalisation, CLAHE and background division: 100 % on all three sheets.
* Histogram equalisation: 100 %, except 93 % on example_1 at s = 0.5.

On the 14 real photos (`photos_summary.md`, 1400 letters, one picture each):

| | grids | letters | words of 112 |
|---|---|---|---|
| as it is | 13 | 1300 | 104 |
| CLAHE first | 13 | 1297 | 102 |
| background normalisation first | 13 | 1299 | 103 |

**Decision:** no normalisation. The ratio threshold and the normalised cross-correlation already ignore the light.

## 3. Why the real photos mattered
The first version used the adaptive threshold. All artificial shadows passed, but 3 of the 14 real photos gave no
grid: in a deep shadow the ink was less than 10 grey levels darker than the paper (C = 10). CLAHE repaired two of
these photos and broke three others. The ratio threshold solved it. A result on artificial data must be checked on
real pictures.
