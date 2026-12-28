# T4 robustness and speed: measurements

Laptop: Intel i5-8265U, 1280×720. Sections 1–4 use generated pictures with known truth, section 5 the real videos.

## 1. Time per stage
`python -m evaluate.benchmark` (`t5_benchmark_*.json`), median over frames 30–359, no window.

| stage | synthetic.mp4 | example2.mp4 |
|---|---|---|
| read frame (decode) | 3.0 ms | 2.9 ms |
| prepare (grey, resize to 640) | 0.8 | 0.9 |
| optical flow + RANSAC homography | 7.0 | 7.3 |
| similarity of the cells (hand check) | 2.7 | 2.6 |
| full detection, when it runs (3.9 % of the frames) | 82 | 66 |
| draw (lines + status bar) | 6.1 | 6.1 |
| **whole loop, median / p95** | **20.7 / 29.4** | **20.7 / 26.7** |

The letters are read in a process of their own (about 0.35 s for English and 0.8 s for Arabic 16×16), while the
video goes on.

## 2. Smallest cell (`t4_cell_size.json`)
One frame, no voting.

| sheet | grid found down to | all letters right down to | ≥ 95 % down to |
|---|---|---|---|
| synthetic 12×12 | 11.1 px | 16.9 px | 14.0 px |
| example_1 (10×10) | 12.5 px | 13.8 px | 12.5 px |
| example_2 (12×12, photo) | 10.5 px | 11.6 px | 10.5 px |

**Guide:** keep English cells at 16 px or more. Arabic needs about 26 px (`b1_arabic.md`).

## 3. Largest tilt (`t4_tilt.json`)
Pinhole camera, true angles. Pitch = about the horizontal axis, yaw = about the vertical axis.

| tilt | letters right in one frame (pitch / yaw) | error of the tracked corners (pitch / yaw) |
|---|---|---|
| 30° | 99 / 100 % | 1.3 / 0.9 px |
| 45° | 100 / 100 % | 2.3 / 1.8 px |
| 60° | 100 / 98 % | 1.0 / 2.3 px |
| 65° | 96 / 97 % | 0.9 / 1.2 px |
| 70° | 87 / 90 % | 1.1 / 1.5 px |
| 75° | 73 / 65 % | 0.9 / 1.6 px |
| 80° | 39 / 5 % | 1.1 / 4.6 px |

* The error stays under 3 px up to 77° (pitch) and 76° (yaw). At 84° the sheet is reported LOST. Between 80° and
  83° the pose is already wrong (up to 18 px) and still shown.
* Reading fails first: the far cells become only a few pixels high.
* `tilt_deg()` is a rough guide from the side lengths, up to 6° too low at 80°. It is only shown.

**Guide:** keep the paper within about 60° of facing the camera.

## 4. Events (`t4_events.json`)
A scripted sequence of 390 frames:

| event | result |
|---|---|
| first sheet | TRACK after 3 frames, 3 of 3 words |
| paper away for 20 frames | LOST, answers kept |
| same paper back, moved by 60 px | TRACK after 2 frames, nothing read again |
| hand over 40 % of the grid, 60 frames | TRACK in all frames |
| paper away for 60 frames | SEARCH; back in TRACK 3 frames after it returns |
| another paper in its place | old answers gone after 6 frames, new words after 7 |
| full detections | 13.1 % of all frames, with the LOST and SEARCH parts |

In normal tracking 3.9 % of the frames get a full detection (limit in the task: 20 %).

## 5. The real videos, in real time (`real_video_live.json`)
`python -m evaluate.real_video --live` plays the stretches at 30 frames per second, with the reading process.

| video, frames | first word | words at the end | frame time median / p95 / longest | full detections |
|---|---|---|---|---|
| English1 0–120 | 2.3 s | 16 of 16 | 14 / 45 / 218 ms | 57 % |
| English1 875–961 | 0.6 s | 15 of 16 | 15 / 52 / 64 ms | 15 % |
| English2 16–153 | 3.4 s | 15 of 16 | 21 / 48 / 60 ms | 56 % |
| English2 954–1366 | 2.0 s | 15 of 16 | 19 / 46 / 107 ms | 20 % |
| Arabic1 0–197 | 1.3 s | 10 of 10 | 21 / 38 / 133 ms | 5 % |
| Arabic1 1019–1132 | 1.3 s | 10 of 10 | 17 / 35 / 112 ms | 6 % |
| Arabic2 0–289 | 1.6 s | 10 of 10 | 17 / 31 / 115 ms | 24 % |
| Arabic2 560–1169 | 5.4 s | 10 of 10 | 18 / 44 / 136 ms | 22 % |

No absent word was announced. The time to the first word includes the time before the sheet is fully in view, and
the detection share is high where there is no sheet to track for a part of the stretch. The number of words at the
end changes by one between runs, because the reading process answers at slightly different frames.

## 6. What the real videos changed in the tracker
* **Voting.** Summing only the three best letters of every frame lost words while the votes grew. Now the scores of
  all letters are averaged.
* **Rotation.** It is decided again with every reading until the words prove it: half of the words, or exact words
  with three letters beyond the third. On the real frames 204 wrong rotations did not show one exact word.
* **Bent paper.** Letters that moved a little inside their cell no longer count as hidden.
* **Coming closer.** When the cells have grown by 25 %, the old votes lose weight and the letters are read again.
* **Part of a sheet.** Two detections of a larger grid restart the reading.
* **Dim light.** Sharpness is measured relative to the brightness of the paper, so reading does not stop.
* **Memory.** A sheet that comes back later, also turned, gets its answers back at once.
* **Pauses.** The search for bent paper gives up after 4 failed starting letters (was 12): on 230 real frames with a
  grid one of the first 3 was good enough. The longest pause fell from 0.5 to about 0.2 s.
