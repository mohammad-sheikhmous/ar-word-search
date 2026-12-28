"""T3: draw the letters A-Z of the template fonts once (dev only: needs Pillow and the fonts).

    python -m evaluate.make_english_glyphs     -> ar_wordsearch/english_glyphs.npz

6 Windows fonts and 2 of OpenCV's own fonts, every letter 128 x 128 px and centred by its
box. ar_wordsearch/sheet_reader.py scales and blurs these pictures to match the sheet.
"""
import os

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.sheet_reader import ALPHABET, GLYPH_FILE

FONT_DIR = os.environ.get("FONT_DIR", r"C:\Windows\Fonts")
TRUETYPE = ["arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "calibrib.ttf", "tahoma.ttf"]
HERSHEY = {"hershey_simplex": cv.FONT_HERSHEY_SIMPLEX, "hershey_duplex": cv.FONT_HERSHEY_DUPLEX}
BIG, SIDE = 480, 128                       # drawn large, stored small


def draw_truetype(path):
    """(26 pictures, usual height of a capital letter) at BIG px."""
    font = ImageFont.truetype(path, 200)
    boxes = [font.getbbox(ch) for ch in ALPHABET]
    out = []
    for ch, (x0, y0, x1, y1) in zip(ALPHABET, boxes):
        img = Image.new("L", (BIG, BIG), 0)
        ImageDraw.Draw(img).text(((BIG - x0 - x1) / 2, (BIG - y0 - y1) / 2), ch, fill=255, font=font)
        out.append(np.asarray(img))
    return out, float(np.median([y1 - y0 for _, y0, _, y1 in boxes]))


def draw_hershey(face):
    out, heights = [], []
    for ch in ALPHABET:
        img = np.zeros((BIG, BIG), np.uint8)
        cv.putText(img, ch, (140, 320), face, 7, 255, 13, cv.LINE_AA)
        x, y, w, h = cv.boundingRect(img)
        heights.append(h)
        out.append(np.roll(img, (BIG // 2 - (y + h // 2), BIG // 2 - (x + w // 2)), axis=(0, 1)))
    return out, float(np.median(heights))


def main():
    drawn = {f: draw_truetype(os.path.join(FONT_DIR, f)) for f in TRUETYPE}
    drawn.update({name: draw_hershey(face) for name, face in HERSHEY.items()})
    small = [[cv.resize(g, (SIDE, SIDE), interpolation=cv.INTER_AREA) for g in pictures]
             for pictures, _ in drawn.values()]
    np.savez_compressed(GLYPH_FILE, fonts=np.array(list(drawn)), glyphs=np.array(small, np.uint8),
                        height=np.float32([h * SIDE / BIG for _, h in drawn.values()]))
    print("saved", GLYPH_FILE, np.shape(small), os.path.getsize(GLYPH_FILE) // 1024, "KB")


if __name__ == "__main__":
    main()
