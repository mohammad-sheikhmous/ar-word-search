"""Synthetic sheet (word-search on a desk) with known size and pose."""
import cv2 as cv
import numpy as np

def grid_letters(n, seed=0, words=()):
    """The n x n letters that sheet() prints: random, with word i planted in row i."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n):
        row = [chr(65 + int(rng.integers(26))) for _ in range(n)]
        if r < len(words):
            row[:len(words[r])] = words[r]
        out.append(row)
    return out

def paper_to_image(angle=0, tilt=0, shift=(0, 0), zoom=0.68):
    """Homography from paper pixels (700 x 900) to the 1280 x 720 frame."""
    src = np.float32([[0, 0], [700, 0], [700, 900], [0, 900]])
    R = cv.getRotationMatrix2D((350, 450), angle, zoom)          # [L1 · cell 22]
    dst = cv.transform(src[None], R)[0] + np.float32([290 + shift[0], -90 + shift[1]])
    dst[0, 0] += tilt
    dst[1, 0] -= tilt
    return cv.getPerspectiveTransform(src, dst.astype(np.float32))

def true_quad(angle=0, tilt=0, shift=(0, 0), zoom=0.68):
    """Exact image corners of the letter lattice (TL, TR, BR, BL of the paper): ground truth."""
    corners = LATTICE.reshape(-1, 1, 2)
    return cv.perspectiveTransform(corners, paper_to_image(angle, tilt, shift, zoom)).reshape(4, 2)

def draw_paper(n, seed=0, words=()):
    """The flat 700 x 900 paper: title, framed n x n grid, word list."""
    paper = np.full((900, 700), 245, np.uint8)
    cv.putText(paper, "WORD SEARCH", (190, 70), 0, 1.4, 20, 3)
    cv.rectangle(paper, (60, 110), (640, 690), 0, 5)
    step = 580 / n
    # size letters by measured height, so every OpenCV version draws them alike
    scale = 0.5 * step / cv.getTextSize("H", 0, 1, 2)[0][1]
    letters = grid_letters(n, seed, words)
    for r in range(n):
        for c in range(n):
            ch = letters[r][c]
            # centred by its ink: by getTextSize alone the letters were 2 px off the true lattice
            stamp = np.zeros((90, 90), np.uint8)
            cv.putText(stamp, ch, (20, 65), 0, scale, 255, 2, cv.LINE_AA)
            x, y, w, h = cv.boundingRect(np.uint8(stamp > 127))
            x0, y0 = round(60 + (c + .5) * step - w / 2) - x, round(110 + (r + .5) * step - h / 2) - y
            place = paper[y0:y0 + 90, x0:x0 + 90]
            place[:] = np.minimum(place, 255 - stamp[:place.shape[0], :place.shape[1]])
    for i, word in enumerate(["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER"]):
        cv.putText(paper, word, (60 + 210 * (i % 3), 750 + 45 * (i // 3)), 0, .8, 30, 2)
    return paper

def bent_sheet(n, seed=0, words=(), sag=45):
    """The sheet with a curved surface: its middle hangs `sag` px lower than its left and right
    edges, so the frame is no quadrilateral any more."""
    img = sheet(n, 6, 0, seed, words)
    x, y = np.meshgrid(np.arange(1280, dtype=np.float32), np.arange(720, dtype=np.float32))
    y -= sag * np.cos(np.clip((x - 640) / 230, -1, 1) * np.pi / 2)
    return cv.remap(img, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

LATTICE = np.float32([[60, 110], [640, 110], [640, 690], [60, 690]])   # on the paper

def sheet(n, angle=0, tilt=0, seed=0, words=(), shift=(0, 0), zoom=0.68):
    paper = draw_paper(n, seed, words)
    M = paper_to_image(angle, tilt, shift, zoom)
    img = cv.warpPerspective(paper, M, (1280, 720), borderValue=110)
    return cv.cvtColor(img, cv.COLOR_GRAY2BGR)

def text_page(framed=False, seed=0):
    """A paper with lines of ordinary text (and optionally a black frame): NOT a grid."""
    rng = np.random.default_rng(seed)
    paper = np.full((630, 490), 245, np.uint8)
    if framed:
        cv.rectangle(paper, (40, 75), (450, 485), 0, 5)
    for i in range(14):
        words = ["".join(chr(97 + int(rng.integers(26))) for _ in range(int(rng.integers(2, 9))))
                 for _ in range(5)]
        cv.putText(paper, " ".join(words), (50, 100 + 27 * i), 0, 0.55, 20, 1, cv.LINE_AA)
    img = np.full((720, 1280), 110, np.uint8)
    img[50:680, 400:890] = paper
    return cv.cvtColor(img, cv.COLOR_GRAY2BGR)

def desk(seed=0):
    """An empty desk with wood-like parallel streaks: NOT a grid."""
    rng = np.random.default_rng(seed)
    streaks = rng.normal(0, 18, (720, 1)).cumsum(axis=0) % 40
    img = (120 + streaks + rng.normal(0, 6, (720, 1280))).clip(0, 255).astype(np.uint8)
    return cv.merge([img // 2, (img * 0.7).astype(np.uint8), img])

def camera_homography(pitch=0.0, yaw=0.0, roll=0.0, f=1000.0, distance=1500.0):
    """Paper -> image for a pinhole camera (focal length f px, image centre (640, 360)).
    The paper (700 x 900 units, centred) is rotated about the horizontal axis (pitch), the
    vertical axis (yaw) and the viewing axis (roll), in true degrees, then placed
    `distance` units in front of the camera. New code; idea like make_variant [L6 · cell 7]."""
    p, y, r = np.radians([pitch, yaw, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    src = np.float32([[0, 0], [700, 0], [700, 900], [0, 900]])
    pts = np.c_[src - (350, 450), np.zeros(4)] @ (Rz @ Ry @ Rx).T + (0, 0, distance)
    dst = f * pts[:, :2] / pts[:, 2:] + (640, 360)
    return cv.getPerspectiveTransform(src, np.float32(dst))

def camera_sheet(n, pitch=0.0, yaw=0.0, roll=0.0, seed=0, words=(), distance=1500.0):
    """(1280x720 BGR frame, true lattice corners) of the sheet seen by a tilted camera."""
    H = camera_homography(pitch, yaw, roll, distance=distance)
    img = cv.warpPerspective(draw_paper(n, seed, words), H, (1280, 720), borderValue=110)
    quad = cv.perspectiveTransform(LATTICE.reshape(-1, 1, 2), H).reshape(4, 2)
    return cv.cvtColor(img, cv.COLOR_GRAY2BGR), quad
