"""Render single letter cells for the reading experiments (dev only).

Hershey fonts are drawn with cv.putText (the same fonts as our templates, so they give an
optimistic "in-bank" score). Windows TrueType fonts are drawn with Pillow: they were NOT used
to build the templates, so they give an honest "hold-out" score. Pillow only draws test
images here; it never reads anything.
"""
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import CELL

FONT_DIR = os.environ.get("FONT_DIR", r"C:\Windows\Fonts")
# only fonts that are not among the templates (evaluate/make_english_glyphs.py)
TTF = {"verdana_bold": "verdanab.ttf", "tahoma_bold": "tahomabd.ttf",
       "segoe_bold": "segoeuib.ttf", "courier_bold": "courbd.ttf"}
HERSHEY = {"hershey_simplex": cv.FONT_HERSHEY_SIMPLEX, "hershey_duplex": cv.FONT_HERSHEY_DUPLEX,
           "hershey_complex": cv.FONT_HERSHEY_COMPLEX, "hershey_triplex": cv.FONT_HERSHEY_TRIPLEX}
BIG = 4 * CELL         # draw large, then shrink like a camera would

def available_ttf():
    return {k: os.path.join(FONT_DIR, f) for k, f in TTF.items()
            if os.path.exists(os.path.join(FONT_DIR, f))}

def read_together(images, module):
    """Read cells that belong together (one font, one condition) as one sheet, like the
    application does: the reader chooses the font style from the whole sheet."""
    rows = [images[i:i + 7] for i in range(0, len(images), 7)]
    rows[-1] = rows[-1] + [np.full_like(images[0], 235)] * (7 - len(rows[-1]))
    cells = module.read_grid(np.vstack([np.hstack(row) for row in rows]))
    return [cell for row in cells for cell in row][:len(images)]

def _draw_ttf(ch, path, height, ref="H"):
    """ref: the letter whose height is `height` (H for Latin). With several letters in ref
    (the Arabic alphabet), the largest width or height among them is `height`, so that wide
    letters such as ش still fit in the cell."""
    from PIL import Image, ImageDraw, ImageFont          # dev-only dependency
    font = ImageFont.truetype(path, int(height * 1.4))
    if len(ref) == 1:
        box = font.getbbox(ref)
        size = box[3] - box[1]
    else:
        size = max(max(b[2] - b[0], b[3] - b[1]) for b in map(font.getbbox, ref))
    font = ImageFont.truetype(path, int(height * 1.4 * height / size))
    img = Image.new("L", (BIG, BIG), 0)
    draw = ImageDraw.Draw(img)
    l, t, r, b = draw.textbbox((0, 0), ch, font=font)
    draw.text(((BIG - (r - l)) / 2 - l, (BIG - (b - t)) / 2 - t), ch, fill=255, font=font)
    return np.array(img)

def _draw_hershey(ch, font, height):
    thick = max(2, int(height / 9))
    scale = height / cv.getTextSize("H", font, 1, thick)[0][1]
    img = np.zeros((BIG, BIG), np.uint8)
    (w, h), _ = cv.getTextSize(ch, font, scale, thick)
    cv.putText(img, ch, ((BIG - w) // 2, (BIG + h) // 2), font, scale, 255, thick, cv.LINE_AA)
    return img

def cell(ch, font, px=CELL, blur=0.0, noise=0.0, angle=0.0, height=0.5, seed=0, ref="H"):
    """One CELL x CELL gray cell: dark letter on light paper.
    px < CELL simulates a small cell in the camera image (shrink, then enlarge back)."""
    font = HERSHEY.get(font, font)              # a Hershey name, a Hershey id, or a .ttf path
    ink = _draw_hershey(ch, font, height * BIG) if isinstance(font, int) \
        else _draw_ttf(ch, font, height * BIG, ref)
    if angle:
        R = cv.getRotationMatrix2D((BIG / 2, BIG / 2), angle, 1)   # [L1 · cell 22]
        ink = cv.warpAffine(ink, R, (BIG, BIG))
    img = 235 - (ink.astype(np.float32) * 205 / 255)               # paper 235, ink 30
    img = cv.resize(img, (px, px), interpolation=cv.INTER_AREA)    # [L1 · cell 18]
    if blur:
        img = cv.GaussianBlur(img, (0, 0), blur * px / CELL)       # [L2/3 · cell 20]
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    img = cv.resize(img, (CELL, CELL), interpolation=cv.INTER_LINEAR)
    return np.clip(img, 0, 255).astype(np.uint8)
