# AR Word Search

**Point a camera at a printed word-search sheet: the answers are drawn on the paper, live.**

[![License: MIT](https://img.shields.io/badge/license-MIT-2f9e63)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-3b82c4)
![OpenCV and NumPy, no machine learning](https://img.shields.io/badge/OpenCV%20%2B%20NumPy-no%20machine%20learning-d9822b)

![The application reads an English sheet, then an Arabic one, and follows both while they move](docs/demo.gif)

<sub>Recorded with the trial camera of the application, which moves a sheet in front of a simulated camera.</sub>

The program finds the grid, reads its letters, searches the words and keeps a coloured line on every word it has
found, while the paper moves, turns and tilts. It reads English and Arabic sheets from 8×8 to 16×16. All of it is
classical computer vision with OpenCV and NumPy: no machine learning and no OCR engine.

This was the final project of a university course in Computer Vision, made by a team of four students
([about the project](#about-the-project)).

## Highlights

* **Works on real photos.** On 14 phone photos with deep shadow, glare and bent paper, it reads 1397 of 1400 letters
  correctly.
* **Fast enough for live video.** 14 to 21 ms per frame at 1280×720 on a laptop processor, without a graphics card.
* **English and Arabic.** Arabic letters with the same body, such as ب ت ث, are told apart by their dots.
* **Stays on the paper.** The lines follow bent paper and a tilt of up to about 60°, and they are not drawn over a hand
  that covers part of the sheet.
* **Algorithms from scratch.** Homography, RANSAC, warping, template matching and morphology are also written with
  NumPy alone. Used in place of OpenCV, they read the same 1644 of 1644 letters on 16 pictures.
* **A complete application.** Word Hunter solves sheets, turns them into a game, prints new ones, and shows every step
  between the photo and the drawing.
* **Measured and tested.** There are 165 automated tests, and the scripts of all experiments are in this repository.

## Quick start

```powershell
git clone https://github.com/mohammad-sheikhmous/ar-word-search.git
cd vision_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1                 # Linux and macOS: source .venv/bin/activate
python -m pip install -r requirements-studio.txt
python -m studio
```

No camera is needed for a first look: the page *Solve* has ready examples, among them the two moving sheets of the
recording above. On Windows, a double click on `start_studio.bat` installs the packages and starts the application.
The project was developed and tested on Windows 10 with Python 3.11 and OpenCV 5.0.

A camera, video, picture or folder can also be opened at once:

```powershell
python -m studio --source examples/example_2.jpg --words examples/words.txt
```

### The solver alone

The solver also runs without the application, in one plain window. It needs only `requirements.txt`.

```powershell
python -m ar_wordsearch --source 0 --words examples/words.txt
```

<details>
<summary>Options and keys</summary>

| Option | Meaning |
|---|---|
| `--source` | camera number, video file or folder of pictures |
| `--words` | one word per line; an Arabic list switches to the Arabic reader |
| `--free-path` | words may turn between any of the 8 neighbouring cells |
| `--mirror` | for a webcam that mirrors the picture |
| `--no-debug` | hide the timings |
| `--width` | width of the window (it can also be resized with the mouse) |

| Key | Action | Key | Action |
|---|---|---|---|
| `q` / Esc | quit | `d` | timings on / off |
| `p` | pause | `b` | numbers of the letters on / off |
| `s` | save a snapshot | `n` | next path of a word (with `--free-path`) |
| `r` | forget the sheet, start again | `c` | next camera |

</details>

For good results keep the cells larger than about 16 px in the picture for English and 26 px for Arabic, and the paper
within about 60° of facing the camera. At exit the numbers of the run are saved in `last_run.json`.

## The application: Word Hunter (صائد الكلمات)

![Six pages of the application: the cover, Solve, Play, Lab, New sheet, and the Lab at night](docs/word_hunter.jpg)

The same solver as a desktop application, in Arabic or English, with a light and a dark look.

| Page | What it is for |
|---|---|
| Home | the cover: the names of the pages are words on a sheet that turns in space. A homography projects it like the lines of the solver, and its inverse leads a click back to a letter |
| Solve | the solver on a camera, video, picture, folder or an example; change the words while it runs, step through a video, save a snapshot |
| Play | find the words with the mouse: against the clock, against the machine, or freely. Works on a picture, a new random sheet or the live camera |
| Lab | **the pipeline step by step**: every picture between the paper and the drawing, for a picture or for a frozen frame of the video or camera |
| New sheet | makes a sheet from your words, tests that the program can read it, and prints it |

The Lab has 15 steps for a picture and 16 for a frozen video frame. The arrow keys move through them, they can be played
like a film, and every step can be compared with the one before. A click on a letter shows how it was read. The steps
call the functions of `ar_wordsearch`, and the tests check that the result is the same. "Save the steps" writes all of
them as a web page with pictures.

The look follows the subject: paper, black print and highlighters. The lines are ink: the photo is multiplied by them,
so the letters under them stay black and easy to read.

<details>
<summary>Keys</summary>

| Key | Action | Key | Action |
|---|---|---|---|
| Ctrl+1 … Ctrl+6 | the pages | `F` / F11 | full screen (Solve, Play) |
| Space | play / pause | `S` | save a snapshot (Solve) |
| ← → | next step or picture | `I` | freeze this frame and open it in the Lab (Solve) |
| `N` | next path of a word (Solve) | `R` | read the sheet again (Solve) |
| Esc | back to the cover | | |

</details>

Files can also be dropped on the window. The window needs at least 1200 × 620 px, and the test videos with 30 frames
per second run in it at 29 to 30.

## How it works

![Five steps: a tilted phone photo half in shadow, its ink, the straight grid, the letters with the words found, and the lines drawn on the photo](docs/pipeline.jpg)

<sub>One of the phone photos on its way through the program. The Lab shows all the steps.</sub>

1. **Video** (`video.py`): the newest camera frame, read in its own thread.
2. **Grid** (`grid.py`, `bent.py`): ink is what is darker than its surroundings, so shadows do not matter. A closed
   frame with a regular lattice of letters inside is a grid. If there is none, the lattice is grown from letter to
   letter and a smooth surface is fitted: this finds bent paper and sheets with a hidden frame corner.
3. **Letters** (`letters.py`, `sheet_reader.py`, `arabic.py`): the straightened grid is compared with letter templates
   by normalised cross-correlation. For English, the font, size and blur are chosen for the whole sheet. Doubtful
   letters are then compared with the clear letters of the same sheet.
4. **Search** (`search.py`, `free_path.py`): 8 directions, exact first, then with a small tolerance for letters that
   scored almost the same. The words found also prove which way up the sheet is.
5. **Tracking** (`tracker.py`): SEARCH → LOCK → READ → TRACK → LOST. Lucas–Kanade and RANSAC follow the paper; a full
   detection runs about once per second. Up to 15 readings per cell are averaged, blurred frames are skipped, and the
   last sheet is remembered.
6. **Drawing** (`overlay.py`): the lines are drawn once on a flat canvas and projected onto every frame. Cells under a
   hand stay free.

Letters are read in a separate process, so reading does not stop the video.

## Results

Laptop with an Intel i5-8265U, 1280×720. Details are in `results/`.

**Photos** (14 phone photos of one sheet with shadow, glare and bends): the live tracker reads 1397 of 1400 letters and
finds 110 of 112 words.

**Recordings** (one English and one Arabic 16×16 sheet held in the hand, two videos of each):

| | English1 | English2 | Arabic1 | Arabic2 |
|---|---|---|---|---|
| letters right in one single frame | 96.6 % | 99.1 % | 88.8 % | 91.4 % |
| words found in one single frame | 90.6 % | 96.9 % | 82.5 % | 88.8 % |
| words found live, in two parts of each video | 16 and 15 of 16 | 15 and 15 of 16 | 10 and 10 of 10 | 10 and 10 of 10 |
| absent words announced | 0 | 0 | 0 | 0 |
| time per frame, median | 14–15 ms | 19–21 ms | 17–21 ms | 17–18 ms |

**Speed**: 21 ms per frame on the generated test videos (48 frames per second without a window), 28–35 frames per
second in the real window on recorded clips.

### Limits

* The recordings show the screen of an older version of this program, so their quality is lower than that of a camera.
  The speed with a live camera has not been measured yet.
* Arabic letters in small cells are the weakest point: one, two or three dots melt together.
* The real tests show three printed sheets only (one for the photos, two for the recordings).
* A word that differs from the sheet in one letter can be announced "with doubt": 7 of 8864 such trap words in single
  frames. The status bar marks these words with "?".

## Tests and experiments

```powershell
python -m unittest                           # 165 tests, a few minutes
python -m evaluate.photos                    # the 14 phone photos
python -m evaluate.make_videos               # test videos with known corners, then:
python -m evaluate.benchmark videos/example2.mp4 --words examples/words.txt
python -m evaluate.smoothing                 # how calm the lines are
python -m evaluate.tilt                      # the largest tilt
python -m evaluate.cell_size                 # the smallest cell
python -m evaluate.events                    # a hand, a lost paper, another sheet
python -m evaluate.arabic                    # Arabic letters in fonts that the program does not know
python -m evaluate.T1.filters                # noise and blur
python -m evaluate.T1.lighting               # uneven light
python -m t6_scratch.compare                 # our own algorithms against OpenCV
python -m evaluate.real_video                # needs the recordings in examples/Videos
python -m evaluate.T3.read_snapshots.py <folder>            # your own photos
```

| Topic | Summary |
|---|---|
| Noise, blur and uneven light | [filters](results/T1/t1_filters_summary.md), [light](results/T1/t1_lighting_summary.md) |
| Real photos | [photos](results/photos_summary.md) |
| Tracking: tilt, cell size, events | [tracking](results/t4_summary.md) |
| Drawing: speed and accuracy of the lines | [drawing](results/t5_summary.md) |
| Algorithms from scratch | [NumPy against OpenCV](results/t6_summary.md) |
| Arabic letters | [Arabic](results/b1_arabic.md) |

## Folders

* `ar_wordsearch/`: the solver. The three `.npz` files hold the letter pictures, so no fonts are needed.
* `studio/`: the application. `pipeline.py` makes the steps of the Lab, `engine.py` runs the solver beside the window,
  `game.py` holds the rules, `maker.py` makes sheets and `theme.py` holds the colours, fonts and shapes of all pages.
* `t6_scratch/`: homography, RANSAC, warping, template matching and morphology with NumPy only.
* `evaluate/`: the experiments. `results/`: their numbers. `tests/`: the unit tests.
* `examples/`: example sheets, phone photos and Arabic sheets, with the true letters. `docs/`: the pictures of this page.
* `evaluate/T3/read_snapshots.py` reads a folder of your own photos. `evalute/b1_simple.py` is a short version of the Arabic experiment.

Names such as `T1`, `t6` and `b1` are the task numbers of the course. Pillow is needed to rebuild the letter pictures
and for some experiments; in the solver it only adds Windows fonts to the small template bank that separates O, Q and D.

## About the project

AR Word Search was the final project of a university course in Computer Vision.

* **The core** was developed by a team of four students: the solver (`ar_wordsearch/`), the algorithms from scratch
  (`t6_scratch/`) and the experiments (`evaluate/`, `results/`).
* **The application** (`studio/`) was built with the help of Claude, from the ideas and the feedback of the team.

## Contributors

<!-- Fill in the four lines: name, link to the GitHub or LinkedIn page, and what this person worked on. -->

* **Mohammad Sheikhmous** ([GitHub](https://github.com/mohammad-sheikhmous))
* **Khaled Tamim** ([GitHub](https://github.com/khaledYaserTamim))
* **Nagham Mujahed** ([GitHub](https://github.com/NaghamMujahed))
* **Zain Rahmon** ([GitHub](https://github.com/zainRhmon10))

## License

The code is released under the [MIT License](LICENSE). Everybody may use, change and share it, also in commercial
projects, as long as the copyright notice stays with it. It comes without any warranty.

The two fonts in `studio/assets/`, Rubik and Readex Pro, have their own licence (SIL Open Font License 1.1). The sheets
`example_1` and `example_2` in `examples/` were provided by the course.

