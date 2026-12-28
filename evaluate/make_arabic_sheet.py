"""B1: make a printable Arabic word-search sheet (dev only: needs Pillow).

    python -m evaluate.make_arabic_sheet     -> examples/Arabic Examples/sheet.png, words.txt, truth.txt

10x10 grid of isolated Arabic letters in Simplified Arabic Bold, a font that was NOT used for
the templates, so results on this sheet are hold-out results. The words are planted in all 8
directions (the normal Arabic direction is right to left), the other cells get random letters.
The word list under the grid is drawn letter by letter from right to left (this Pillow cannot
join Arabic letters; isolated letters are what the grid uses anyway).
Print it on A4, or warp it in software for tests (tests/test_arabic.py).
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ar_wordsearch.arabic import ALPHABET

FONT = r"C:\Windows\Fonts\simpbdo.ttf"
TITLE_FONT = r"C:\Windows\Fonts\arialbd.ttf"
OUT = os.path.join("examples", "Arabic Examples")
N, CELL_PX, X0, Y0 = 10, 100, 120, 260                    # grid geometry on a 1240x1754 page
WORDS = ["كاميرا", "بكسل", "مرشح", "روبوت", "ثابت", "ضجيج", "تتبع", "ظل"]   # all in the grid
ABSENT = ["قلم"]                                           # in the word list, not in the grid
DIRS = [(0, -1), (0, 1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]   # (dr, dc)

def plant(seed=3):
    """Place every word in the grid (first letter first, any of 8 directions)."""
    rng = np.random.default_rng(seed)
    grid = [[None] * N for _ in range(N)]
    for k, word in enumerate(WORDS):
        for _ in range(1000):
            dr, dc = DIRS[k % 8] if rng.random() < 0.7 else DIRS[rng.integers(8)]
            r, c = int(rng.integers(N)), int(rng.integers(N))
            cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
            if all(0 <= y < N and 0 <= x < N and grid[y][x] in (None, ch)
                   for (y, x), ch in zip(cells, word)):
                for (y, x), ch in zip(cells, word):
                    grid[y][x] = ch
                break
        else:
            raise RuntimeError("could not place " + word)
    for r in range(N):
        for c in range(N):
            grid[r][c] = grid[r][c] or ALPHABET[rng.integers(len(ALPHABET))]
    return grid

def contains(grid, word):
    for r in range(N):
        for c in range(N):
            for dr, dc in DIRS:
                cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
                if all(0 <= y < N and 0 <= x < N for y, x in cells) and \
                        "".join(grid[y][x] for y, x in cells) == word:
                    return True
    return False

def letter_font(size_px):
    """Font size at which the largest letter (width or height) is size_px."""
    f = ImageFont.truetype(FONT, 100)
    big = max(max(b[2] - b[0], b[3] - b[1]) for b in map(f.getbbox, ALPHABET))
    return ImageFont.truetype(FONT, int(100 * size_px / big))

def centred(draw, ch, cx, cy, font):
    l, t, r, b = draw.textbbox((0, 0), ch, font=font)
    draw.text((cx - (r - l) / 2 - l, cy - (b - t) / 2 - t), ch, font=font, fill=0)

def main():
    grid = plant()
    assert not any(contains(grid, w) for w in ABSENT)
    page = Image.new("L", (1240, 1754), 255)
    d = ImageDraw.Draw(page)
    centred(d, "WORD SEARCH  (B1)", 620, 150, ImageFont.truetype(TITLE_FONT, 64))
    d.rectangle([X0 - 8, Y0 - 8, X0 + N * CELL_PX + 8, Y0 + N * CELL_PX + 8], outline=0, width=8)
    font = letter_font(0.62 * CELL_PX)
    for r in range(N):
        for c in range(N):
            centred(d, grid[r][c], X0 + (c + .5) * CELL_PX, Y0 + (r + .5) * CELL_PX, font)
    small = letter_font(48)
    for k, word in enumerate(WORDS + ABSENT):              # word list, right to left
        col, row = k % 3, k // 3
        x = 1120 - col * 340
        for ch in word:
            centred(d, ch, x - 24, 1420 + row * 90, small)
            x -= 52
    os.makedirs(OUT, exist_ok=True)
    page.save(os.path.join(OUT, "sheet.png"))
    with open(os.path.join(OUT, "words.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(WORDS + ABSENT) + "\n")
    with open(os.path.join(OUT, "truth.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(" ".join(row) for row in grid) + "\n")
    print("saved", OUT)

if __name__ == "__main__":
    main()
