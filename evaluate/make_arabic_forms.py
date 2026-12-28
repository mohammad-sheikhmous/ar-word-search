"""B1: draw the joined forms of the Arabic letters once (dev only: needs Pillow and the font).

    python -m evaluate.make_arabic_forms     -> ar_wordsearch/arabic_forms.npz

OpenCV cannot write Arabic. An Arabic letter has up to 4 shapes: alone, at the start, in the
middle and at the end of a word. Unicode has a code for every shape, so each one can be drawn
as a small picture here; arabic.word_image puts the pictures side by side in the status bar.
"""
import os
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.arabic import ALPHABET, FORMS_FILE

FONT = os.path.join(os.environ.get("FONT_DIR", r"C:\Windows\Fonts"), "tahomabd.ttf")
SIZE, HEIGHT, WIDTH, BASE, PEN = 48, 80, 112, 54, 16     # px; the pen starts at (PEN, BASE)
SHAPES = ("<isolated>", "<initial>", "<medial>", "<final>")


def codes():
    """{(letters, shape): character} from the Unicode table of the joined forms."""
    table = {}
    for number in range(0xFE80, 0xFEFD):
        kind = unicodedata.decomposition(chr(number)).split()
        if kind:
            table["".join(chr(int(c, 16)) for c in kind[1:]), kind[0]] = chr(number)
    return table


def main():
    font, table = ImageFont.truetype(FONT, SIZE), codes()
    pictures, advance = [], []
    for letter in ALPHABET + ["لا"]:
        for shape in SHAPES:
            # a letter that never joins the next one (alef, dal, reh, waw) has only 2 shapes
            other = "<isolated>" if shape == "<initial>" else "<final>"
            ch = table.get((letter, shape)) or table[letter, other]
            img = Image.new("L", (WIDTH, HEIGHT), 0)
            ImageDraw.Draw(img).text((PEN, BASE), ch, fill=255, font=font, anchor="ls")
            pictures.append(np.asarray(img))
            advance.append(round(font.getlength(ch)))
    np.savez_compressed(FORMS_FILE, pictures=np.array(pictures).reshape(-1, 4, HEIGHT, WIDTH),
                        advance=np.array(advance).reshape(-1, 4), pen=PEN)
    print("saved", FORMS_FILE, len(pictures), "pictures,", os.path.getsize(FORMS_FILE) // 1024, "KB")


if __name__ == "__main__":
    main()
