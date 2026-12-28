# B1 Arabic letters

    python -m ar_wordsearch --source 0 --words "examples/Arabic Examples/words.txt"
    python -X utf8 -m evaluate.arabic          # sections 2 to 5 -> results/b1_arabic.json
    python -X utf8 -m evaluate.real_video      # section 6 -> results/real_video.json

## 1. How it works (`ar_wordsearch/arabic.py`)
* An Arabic word list switches the program to Arabic. The words are cleaned: vowel marks and tatweel are removed, and
  other spellings become one of the 28 letters of the grid (أ إ آ → ا, ى ئ → ي, ؤ → و, ة → ه).
* Grid, tracking, voting and search are the same code as for English. Right to left is one of the 8 directions.
* Reading a cell:
  1. The cell is sharpened, unless it is noisy: dots that melted together separate again.
  2. Adaptive threshold and connected components. The largest piece is the body, small pieces near it are dots.
  3. Three template scores: the body gives the group of letters with the same body (ب ت ث ن ي), the whole letter
     and the grey picture give the letter. A letter whose dots are on the wrong side loses points.
  4. The scores of up to 15 frames are averaged. Doubtful letters are then compared with the clear letters of the
     same sheet, which have exactly its font.
* The exact number of dots is not trusted: in bold fonts two or three dots touch.
* Before the whole sheet is read, 32 cells are read in each of the 4 rotations: only the right one looks like Arabic.
* The status bar shows the words with joined letters. OpenCV cannot write Arabic, so the forms are stored pictures.

## 2. Single cells in fonts the program has not seen
Arabic: 5 fonts × 28 letters. English: 4 fonts × 26 letters, every letter once.

| condition | English | Arabic | Arabic, right group |
|---|---|---|---|
| 48 px cell | 94.2 % | 100 % | 100 % |
| 32 px | 95.2 % | 100 % | 100 % |
| 24 px | 95.2 % | 99.3 % | 100 % |
| 20 px | 97.1 % | 95.0 % | 97.9 % |
| 16 px | 96.2 % | 91.4 % | 99.3 % |
| 12 px | 95.2 % | 78.6 % | 86.4 % |
| blur σ 1.0 | 95.2 % | 100 % | 100 % |
| blur σ 1.5 | 97.1 % | 97.9 % | 100 % |
| noise σ 15 | 88.5 % | 100 % | 100 % |

The right Arabic letter is among the best three in 99.1 % of all cells. Small cells cost Arabic more: a dot is only 2
to 4 px wide in a 20 px cell. English loses a few letters in unseen fonts at every size.

## 3. When are the dots lost?

| condition | dots found | false dots | wrong letters of 140 | of these: dots lost / wrong group |
|---|---|---|---|---|
| 48 and 32 px | 100 % | 0 % | 0 | – |
| 24 px | 97.3 % | 1.5 % | 1 | 1 / 0 |
| 20 px | 92.0 % | 0 % | 7 | 2 / 3 |
| 16 px | 72.0 % | 1.5 % | 12 | 4 / 1 |
| 12 px | 64.0 % | 30.8 % | 30 | 1 / 19 |
| blur σ 1.5 | 93.3 % | 0 % | 3 | 2 / 0 |

`b1_simple.py` repeats this in a short form with two fonts (`b1_simple.json`): 90 % of the dots are seen down to 20 px.

## 4. Weight of the dot check
Weight 0 → 94.6 %, 0.05 → 95.5 %, **0.1 → 95.8 %**, 0.2 → 95.4 %. The check adds about one point: most of the work is
done by the templates, which already contain the dots.

## 5. The printed test sheet (`sheet.png`, unseen font, turned by 10°)
10×10 letters, 8 words in all directions and one absent word. One frame:

| cell in the frame | letters right | words found of 8 |
|---|---|---|
| 48, 42, 36 and 30 px | 100 | 8 |
| 26 px | 99 | 8 |
| 22 px | 94 | 6 |
| 19 px | 86 | 4 |
| 16 px | 74 | 2 |
| 14 px | 59 | 1 |
| 12 px | grid not found | – |

The absent word was never reported. The four reference sheets (8, 11, 13 and 16) are read without a mistake
(`tests/test_arabic.py`).

## 6. Real videos
A printed 16×16 sheet held in the hand, 16 separate frames of each video, then live:

| | Arabic1 | Arabic2 |
|---|---|---|
| letters right in one frame | 88.8 % (worst frame 80.1 %) | 91.4 % (worst frame 47.7 %) |
| words found in one frame | 82.5 % | 88.8 % |
| words live, at the end | 10 of 10 | 10 of 10 |
| absent words announced | 0 | 0 |

Voting makes the difference between one frame and the live result.

## 7. Limits
* Keep the cells at about 26 px or more. Below that the dots melt together.
* Isolated letters only, as in a word-search grid.
* One real sheet, filmed twice as a screen recording. A live camera still has to be tested.
* A word with a letter outside the 28 (Persian پ) cannot be found.
