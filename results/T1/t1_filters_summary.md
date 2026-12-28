# T1 noise and blur

`python -m evaluate.T1.filters` → `t1_filters.json`, `t1_filters.csv`. One frame, no voting. Sheets in a 1280×720
frame: synthetic 12×12, example_1 (scaled 0.45), example_2 (scaled 0.75). The filter is applied to the whole frame.

## 1. Letters read correctly (synthetic / example_1 / example_2, in %)

| disturbance | no filter | Gaussian 5×5 | median 5×5 | bilateral |
|---|---|---|---|---|
| none | 100 / 100 / 100 | 99 / 100 / 100 | 92 / 100 / 99 | 99 / 100 / 100 |
| Gaussian noise, σ 20 | 100 / 100 / 100 | 100 / 100 / 100 | 94 / 100 / 99 | 100 / 100 / 100 |
| salt and pepper, 4 % | 96 / 100 / 95 | 98 / 100 / 99 | 94 / 100 / 99 | 96 / 100 / 93 |
| motion blur 9 px, 0° | 80 / 100 / 87 | 75 / 100 / 85 | 71 / 100 / 78 | 74 / 100 / 82 |
| motion blur 9 px, 45° | 66 / 100 / 93 | 69 / 100 / 87 | 65 / 100 / 86 | 62 / 100 / 85 |
| motion blur 9 px, 90° | 57 / 100 / 70 | 62 / 100 / 77 | 69 / 100 / 89 | 53 / 100 / 75 |

The grid was found in all cases.

## 2. PSNR against the clean frame (dB), and time

| disturbance | no filter | Gaussian | median | bilateral |
|---|---|---|---|---|
| Gaussian noise, example_2 | 22.2 | 28.9 | 27.2 | **30.9** |
| salt and pepper, example_2 | 19.4 | 27.4 | **28.2** | 21.3 |
| motion blur 0°, example_2 | 24.9 | 24.5 | 24.3 | 24.6 |
| time per frame | – | 0.2–0.5 ms | 1.5–2.6 ms | 4–6 ms |

## 3. What we learned
* **Gaussian noise:** the bilateral filter gives the best PSNR, but the letters are read as well without a filter.
  The reader compares whole letters with templates, and that averages the noise.
* **Salt and pepper:** the median gives the best PSNR. The bilateral filter keeps the specks: a speck differs so
  much from its neighbours that it is treated like an edge.
* **Motion blur:** no filter brings the sharpness back, and the PSNR hardly changes. The gains and losses of a few
  letters go in both directions. The application skips blurred frames and averages several readings instead.
* **PSNR does not predict reading:** on example_2 the bilateral filter gains 2 dB on salt and pepper and loses 2 %.

**Decision:** no filter on the whole frame. Only the test "is this a grid?" (`grid.analyse`) uses a 5×5 median.
In the first version camera noise (σ 12 or more) turned specks into "letters" there, and the grid was lost.

## 4. Limits
Artificial noise on three sheets. The noise of a camera is compressed and depends on the brightness.
