"""T3: English letter recognition.

read_grid reads a whole rectified grid: sheet_reader compares all letters with grey templates
in the font, size and blur of this sheet, and read_cell helps with the similar letters O, Q, D.

read_cell reads ONE cell from its cut-out shape, with appearance and shape templates. Its
bank combines OpenCV Hershey glyphs with whichever selected Windows TrueType fonts are
available. Pillow only renders templates; matching and ranking use NumPy and OpenCV. The
cached bank is validated against code, fonts and versions.
"""
from hashlib import sha256
from io import BytesIO
import inspect
import os
from pathlib import Path
from zipfile import BadZipFile

import cv2 as cv
import numpy as np

try:
    import PIL
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # Optional fonts are skipped; Hershey templates remain usable.
    PIL = Image = ImageDraw = ImageFont = None

from . import sheet_reader
from .preprocess import CELL
from .sheet_reader import ALPHABET, decide, warm_up  # noqa: F401  (reading process: letters.warm_up)

SIZE = 32
FONTS = (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX,
         cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX)
_FONT_NAMES = ("timesbd.ttf", "arialbd.ttf", "calibrib.ttf",
               "arial.ttf", "tahoma.ttf", "times.ttf")
_FONT_DIR = Path(os.environ.get("AR_WORDSEARCH_FONT_DIR") or
                 (Path(os.environ["WINDIR"]) / "Fonts" if os.environ.get("WINDIR") else ""))


def _load_font_sources():
    sources = {}
    if ImageFont is not None:
        for name in _FONT_NAMES:
            try:
                sources[name] = (_FONT_DIR / name).read_bytes()
            except OSError:
                continue
    return tuple(sources), sources


SELECTED_FONTS, FONT_SOURCES = _load_font_sources()


def normalize(mask):
    """Crop a binary glyph and centre it in a 32×32 cell without distorting it."""
    x, y, w, h = cv.boundingRect(mask)
    if not w:
        return np.zeros((SIZE, SIZE), np.uint8)
    crop = mask[y:y + h, x:x + w]
    scale = (SIZE - 4) / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.zeros((SIZE, SIZE), np.uint8)
    x, y = (SIZE - nw) // 2, (SIZE - nh) // 2
    out[y:y + nh, x:x + nw] = cv.resize(crop, (nw, nh), interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(out, (3, 3), 0)


def holes(norm):
    """Count enclosed glyph holes (for example O=1 and B=2)."""
    binary = np.uint8(norm > 100) * 255
    _, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else int((hierarchy[0][:, 3] >= 0).sum())


def unit(img):
    """Zero-mean, unit-length appearance vector for normalized correlation."""
    v = img.astype(np.float32).ravel()
    v -= v.mean()
    return v / max(float(np.linalg.norm(v)), 1e-6)


def _font_templates():
    for name in SELECTED_FONTS:
        font = ImageFont.truetype(BytesIO(FONT_SOURCES[name]), 140)
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            image = Image.new("L", (240, 240), 0)
            ImageDraw.Draw(image).text((120, 120), letter, font=font, fill=255, anchor="mm")
            yield letter, normalize(np.asarray(image)), None


def _base_templates():
    bank = []
    for code in range(65, 91):
        for font in FONTS:
            for thickness in (7, 11):
                image = np.zeros((200, 200), np.uint8)
                cv.putText(image, chr(code), (40, 150), font, 4, 255, thickness, cv.LINE_AA)
                bank.append((chr(code), normalize(image), None))
    # A curved J and varied I bars cover shapes not represented well by Hershey strokes.
    points = np.int32([[100, 25], [100, 125], [98, 143], [90, 157],
                       [78, 166], [63, 168], [49, 162], [40, 150]])
    for thickness in (22, 30):
        image = np.zeros((200, 200), np.uint8)
        cv.polylines(image, [points], False, 255, thickness, cv.LINE_AA)
        bank.append(("J", normalize(image), None))
    for bar_width in (40, 60, 80):
        for stem_width in (18, 28):
            for bar_height in (18, 28):
                image = np.zeros((200, 200), np.uint8)
                cv.rectangle(image, (100 - stem_width // 2, 30),
                             (100 + stem_width // 2, 170), 255, -1)
                cv.rectangle(image, (100 - bar_width // 2, 30),
                             (100 + bar_width // 2, 30 + bar_height), 255, -1)
                cv.rectangle(image, (100 - bar_width // 2, 170 - bar_height),
                             (100 + bar_width // 2, 170), 255, -1)
                bank.append(("I", normalize(image), None))
    return bank


def extract_features(norm):
    """Compact geometric descriptor: occupancy, projections, edge profiles and holes."""
    binary = np.uint8(norm > 100)
    x, y, w, h = cv.boundingRect(binary)
    if w == 0 or h == 0:
        return None
    crop = binary[y:y + h, x:x + w]
    image = cv.resize(crop.astype(np.float32), (32, 32), interpolation=cv.INTER_AREA)
    occupancy = cv.resize(image, (4, 4), interpolation=cv.INTER_AREA).ravel()
    profiles = np.r_[image.mean(axis=0).reshape(8, 4).mean(axis=1),
                     image.mean(axis=1).reshape(8, 4).mean(axis=1)]
    ink = image >= .5
    directions = np.stack((ink, ink[:, ::-1], ink.T, ink.T[:, ::-1]))
    valid = directions.any(axis=2)
    edges = np.where(valid, directions.argmax(axis=2) / 31, 1.0)
    edge_profiles = edges.reshape(4, 8, 4).mean(axis=2).ravel()
    return np.r_[occupancy, profiles, edge_profiles, w / max(h, w),
                 h / max(h, w), holes(norm) / 2].astype(np.float32)


def _build_templates():
    templates = _base_templates()
    templates.extend(_font_templates())
    templates = [(letter, image, holes(image)) for letter, image, _ in templates]
    return templates


_CACHE = Path(__file__).with_name("letter_bank.npz")
_EXPECTED = 222 + 26 * len(SELECTED_FONTS)


def _signature():
    source = "".join(inspect.getsource(fn) for fn in
                     (normalize, holes, _base_templates, _font_templates,
                      extract_features, unit))
    source += repr((SIZE, FONTS, cv.__version__, np.__version__,
                    getattr(PIL, "__version__", None), SELECTED_FONTS,
                    getattr(getattr(ImageFont, "core", None), "freetype2_version", None)))
    source += repr([(name, sha256(FONT_SOURCES[name]).hexdigest()) for name in SELECTED_FONTS])
    return sha256(source.encode("utf-8")).hexdigest()


def _load_bank():
    signature = _signature()
    try:
        with np.load(_CACHE, allow_pickle=False) as data:
            if data["signature"].item() != signature:
                raise ValueError("template bank version differs")
            images, labels, counts = data["images"], data["labels"], data["holes"]
            appearance, geometry = data["bank"], data["features"]
            if (len(labels) != _EXPECTED or images.shape != (_EXPECTED, SIZE, SIZE)
                    or appearance.shape != (_EXPECTED, SIZE * SIZE)
                    or geometry.shape != (_EXPECTED, 67) or counts.shape != (_EXPECTED,)
                    or set(labels) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                    or not np.isfinite(appearance).all() or not np.isfinite(geometry).all()):
                raise ValueError("invalid template bank")
            return ([(str(l), im, int(h)) for l, im, h in zip(labels, images, counts)],
                    appearance, geometry, labels)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        templates = _build_templates()
        images = np.stack([item[1] for item in templates])
        labels = np.asarray([item[0] for item in templates])
        counts = np.asarray([item[2] for item in templates])
        appearance = np.stack([unit(image) for image in images])
        geometry = np.stack([extract_features(image) for image in images])
        try:
            np.savez_compressed(_CACHE, signature=signature, images=images, bank=appearance,
                                features=geometry, labels=labels, holes=counts)
        except OSError:
            pass
        return templates, appearance, geometry, labels


TEMPLATES, BANK, FEATURE_BANK, LABELS = _load_bank()
BANK_HOLES = np.asarray([item[2] for item in TEMPLATES])
LETTER_INDICES = [np.flatnonzero(LABELS == chr(65 + i)) for i in range(26)]
FEATURE_WEIGHTS = np.r_[np.full(16, .25 / 16), np.full(16, .20 / 16),
                        np.full(32, .35 / 32), np.full(2, .10 / 2), .10]
GEOMETRY_WEIGHT = .65


def segment(cell):
    """Return the centred primary letter component in a grid cell, or None."""
    margin = CELL // 10
    roi = cv.resize(cell[margin:-margin, margin:-margin], None, fx=3, fy=3,
                    interpolation=cv.INTER_CUBIC)
    _, binary = cv.threshold(roi, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    count, labels, stats, centers = cv.connectedComponentsWithStats(binary)
    middle = binary.shape[0] / 2
    keep = [i for i in range(1, count) if stats[i, cv.CC_STAT_AREA] > 40
            and np.abs(centers[i] - middle).max() < .33 * binary.shape[0]]
    if not keep:
        return None
    best = max(keep, key=lambda i: stats[i, cv.CC_STAT_AREA])
    return np.uint8(labels == best) * 255


def read_cell(cell):
    """Return the three highest-scoring (letter, matcher score) candidates."""
    mask = segment(cell)
    if mask is None:
        return [("?", 0.0)] * 3
    norm = normalize(mask)
    features = extract_features(norm)
    if features is None:
        return [("?", 0.0)] * 3
    appearance = (BANK @ unit(norm) + 1) / 2
    distance = np.sqrt(((FEATURE_BANK - features) ** 2) @ FEATURE_WEIGHTS)
    scores = .35 * appearance + GEOMETRY_WEIGHT * (1 - distance)
    best = np.asarray([scores[indices].max() for indices in LETTER_INDICES])
    top = np.argsort(-best, kind="stable")[:3]
    return [(chr(65 + int(i)), float(best[i])) for i in top]


def turns(warped):
    """Rotations of the sheet worth reading (0-3 quarter turns). English letters turned by 180
    degrees often look like letters again (H, I, N, O, S, X, Z), so the scores do not tell
    which way is up: search.solve has to look for words in all four."""
    return range(4)


def read_sheet(warped, wanted=None):
    """(scores: rows x cols x 26, pictures of the cells) of a rectified grid, for one frame.
    wanted is accepted like in arabic.read_sheet but not used: all letters are read together."""
    scores, pictures, styles = sheet_reader.read(warped)
    rows, cols = warped.shape[0] // CELL, warped.shape[1] // CELL
    scores = scores.reshape(rows, cols, -1)
    # O, Q and D differ in one small detail (tail, straight side). When two of them score
    # nearly the same on a sharp sheet, the shape features of read_cell decide.
    sharp = styles[0][2] <= 1.2
    for r, c in np.ndindex(rows, cols) if sharp else ():
        second, best = np.argsort(scores[r, c])[-2:]
        alike = ALPHABET[second] in "OQD" and ALPHABET[best] in "OQD"
        if alike and scores[r, c, best] - scores[r, c, second] < .06:
            for letter, score in read_cell(warped[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]):
                if letter != "?":
                    scores[r, c, ALPHABET.index(letter)] += .5 * score
    return scores, pictures


def read_grid(warped):
    """The three best (letter, score) candidates of every cell of a rectified grid."""
    return decide(*read_sheet(warped), ALPHABET)
