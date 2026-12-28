
import os
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ar_wordsearch.arabic import LETTERS, pieces
from ar_wordsearch.letters import normalize

FONT_DIR = os.environ.get("FONT_DIR", r"C:\Windows\Fonts")
# 9 template fonts. 4 bold ones first; adding 5 more raised hold-out accuracy 90.5 -> 94.0 %
# (first version of the reader). NOT used here, kept for honest hold-out tests: Simplified Arabic
# (simpbdo, the printed test sheet), Traditional Arabic, Tahoma, Segoe UI, MS Sans Serif.
TEMPLATE_FONTS = ["tahomabd.ttf", "arialbd.ttf", "timesbd.ttf", "segoeuib.ttf", "majallab.ttf",
                  "arial.ttf", "times.ttf", "courbd.ttf", "calibri.ttf"]
OUT = os.path.join("ar_wordsearch", "arabic_templates.npz")

def draw(ch, path, size=160, canvas=240):
    """White letter on black, centred, about `size` px for the tallest letters."""
    font = ImageFont.truetype(path, size)
    img = Image.new("L", (canvas, canvas), 0)
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), ch, font=font)
    d.text(((canvas - (r - l)) / 2 - l, (canvas - (b - t)) / 2 - t), ch, fill=255, font=font)
    return np.uint8(np.array(img) > 127) * 255

def main():
    index, bodies, fulls, glyphs = [], [], [], []
    for f in TEMPLATE_FONTS:
        path = os.path.join(FONT_DIR, f)
        for i, (ch, _, dots, _) in enumerate(LETTERS):
            mask = draw(ch, path)
            body, dot_list, full = pieces(mask)
            if len(dot_list) > dots and ch != "\u0643":           # kaf has an inner mark
                print(f"{f}: letter {i} has {len(dot_list)} dot pieces, expected {dots}")
            index.append(i)
            bodies.append(normalize(body))
            fulls.append(normalize(full))
            if f == TEMPLATE_FONTS[0]:
                ys, xs = np.nonzero(full)
                crop = full[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                glyphs.append(cv.resize(crop, (crop.shape[1] * 40 // crop.shape[0], 40),
                                        interpolation=cv.INTER_AREA))
    width = max(g.shape[1] for g in glyphs)
    glyph_arr = np.zeros((len(glyphs), 40, width), np.uint8)
    glyph_w = np.array([g.shape[1] for g in glyphs])
    for k, g in enumerate(glyphs):
        glyph_arr[k, :, :g.shape[1]] = g
    np.savez_compressed(OUT, index=np.array(index), body=np.array(bodies), full=np.array(fulls),
                        glyph=glyph_arr, glyph_width=glyph_w)
    print("saved", OUT, len(index), "templates,", os.path.getsize(OUT) // 1024, "KB")

if __name__ == "__main__":
    main()
