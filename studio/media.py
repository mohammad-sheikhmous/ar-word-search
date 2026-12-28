"""Where the pictures come from: a camera, a video file, picture files, or a trial camera that
moves a picture of a sheet as a hand would. One interface for all.

ar_wordsearch.video.Source reads frames one after another. An application also needs to jump in
a video, to show one single picture, and to open files with Arabic names."""
import os

import cv2 as cv
import numpy as np

from ar_wordsearch.grid import detect
from ar_wordsearch.video import Source

PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv")
TRIAL = "trial:"                 # "trial:sheet.png" is the trial camera above this sheet


def read_picture(path):
    """The picture in a file, or None. cv.imread cannot open names with Arabic letters on
    Windows, so the bytes are read first."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None


def write_picture(path, picture):
    """Save a picture, also under an Arabic name. False when the folder does not allow it."""
    ok, data = cv.imencode(os.path.splitext(path)[1], picture)
    try:
        data.tofile(path)
    except OSError:
        return False
    return ok


class TrialCamera:
    """A sheet in the hand above a desk, seen by a pinhole camera: it turns, tilts, comes nearer
    and goes away. For showing the tracking without a camera; nothing is measured with it."""
    WIDTH, HEIGHT, FOCUS = 1280, 720, 1100.0

    def __init__(self, path):
        page = read_picture(path)
        if page is None:
            raise IOError(f"cannot read the picture: {path}")
        grid = detect(page)
        h, w = page.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) if grid is None else grid.corners
        side = float(np.sqrt(cv.contourArea(corners)))
        k = min(1.0, 800 / side)                 # the grid is about 500 px high in the frame:
        self.page = cv.resize(page, None, fx=k, fy=k, interpolation=cv.INTER_AREA)     # few px are lost
        self.middle, self.side = corners.mean(axis=0) * k, side * k
        rng = np.random.default_rng(0)
        y, x = np.mgrid[0:self.HEIGHT, 0:self.WIDTH].astype(np.float32)
        light = 1.04 - .34 * np.hypot((x - 460) / 1100, (y - 180) / 760)
        streaks = cv.GaussianBlur(rng.normal(0, 60, (self.HEIGHT, self.WIDTH)).astype(np.float32), (0, 0), 60, None, 1.2)
        self.desk = np.uint8(np.clip(np.float32((74, 92, 108)) + streaks[..., None], 0, 255))
        self.light = np.uint8(np.clip(255 * light, 0, 255))[..., None].repeat(3, axis=2)
        self.noise = np.uint8(rng.integers(0, 9, (self.HEIGHT + 64, self.WIDTH + 64, 3)))

    def frame(self, seconds):
        s = np.sin
        roll, pitch, yaw = (np.radians(v) for v in (
            9 * s(.55 * seconds) + 6 * s(.23 * seconds), 21 * s(.43 * seconds), 24 * s(.31 * seconds)))
        distance = self.FOCUS * self.side / 520 * (1 + .13 * s(.27 * seconds))
        shift = 70 * s(.37 * seconds), 26 * s(.52 * seconds)
        Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -s(pitch)], [0, s(pitch), np.cos(pitch)]])
        Ry = np.array([[np.cos(yaw), 0, s(yaw)], [0, 1, 0], [-s(yaw), 0, np.cos(yaw)]])
        Rz = np.array([[np.cos(roll), -s(roll), 0], [s(roll), np.cos(roll), 0], [0, 0, 1]])
        h, w = self.page.shape[:2]
        page = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        points = np.c_[page - self.middle, np.zeros(4)] @ (Rz @ Ry @ Rx).T + (0, 0, distance)
        image = self.FOCUS * points[:, :2] / points[:, 2:] + (self.WIDTH / 2, self.HEIGHT / 2) + shift
        H = cv.getPerspectiveTransform(page, np.float32(image))                   # [L2/3 · cell 12]
        out = self.desk.copy()
        cv.warpPerspective(self.page, H, (self.WIDTH, self.HEIGHT), dst=out, borderMode=cv.BORDER_TRANSPARENT)
        out = cv.multiply(out, self.light, scale=1 / 255)
        dy, dx = (int(v) % 64 for v in (seconds * 1777, seconds * 3331))
        return cv.add(out, self.noise[dy:dy + self.HEIGHT, dx:dx + self.WIDTH])


def kind_of(path):
    """"camera", "video", "trial", "pictures", "words" or None (a file that we cannot use)."""
    name = path.lower()
    if name.startswith(TRIAL):
        return "trial"
    if path.isdigit():
        return "camera"
    if os.path.isdir(path) or name.endswith(PICTURES):
        return "pictures"
    if name.endswith(VIDEOS):
        return "video"
    return "words" if name.endswith(".txt") else None


class Media:
    """kind: "camera", "video", "trial" or "pictures". position and length count frames or
    pictures; a camera has no length. timed: the frames have to be shown at a certain speed."""

    def __init__(self, path):
        self.path, self.kind = path, kind_of(path)
        self.position, self.length, self.fps = 0, 0, 30.0
        self.camera = self.cap = self.trial = None
        self.timed = self.kind in ("video", "trial")
        if self.kind == "camera":
            self.camera = Source(path)
        elif self.kind == "trial":
            self.trial = TrialCamera(path[len(TRIAL):])
        elif self.kind == "video":
            self.cap = cv.VideoCapture(path)                              # [L7 · cell 20]
            if not self.cap.isOpened():
                raise IOError(f"cannot open the video: {path}")
            self.length = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv.CAP_PROP_FPS) or 30.0
            self.fps = self.fps if 1 <= self.fps <= 240 else 30.0
            self.position = -1                                            # no frame read yet
        elif self.kind == "pictures":
            self.files = [path] if os.path.isfile(path) else sorted(
                os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(PICTURES))
            self.length = len(self.files)
            if not self.files:
                raise IOError(f"no pictures in the folder: {path}")
        else:
            raise IOError(f"unknown kind of file: {path}")

    @property
    def name(self):
        """Name of the file that is shown now."""
        path = self.files[self.position] if self.kind == "pictures" else self.path
        return os.path.basename(os.path.normpath(path))

    def read(self):
        """The newest frame of a camera, the next one of a video, the chosen picture. None at
        the end of a video, or when nothing can be read."""
        if self.camera:
            return self.camera.read()
        if self.kind == "pictures":
            return read_picture(self.files[self.position])
        if self.trial:
            self.position += 1
            return self.trial.frame(self.position / self.fps)
        ok, frame = self.cap.read()                                       # [L7 · cell 20]
        if not ok:
            return None
        self.position += 1
        return frame

    def skip(self, count):
        """Leave out frames of a video: they are decoded, but nobody looks at them."""
        if self.trial:
            self.position += count
            return
        for _ in range(count):
            if self.cap is None or not self.cap.grab():
                return
            self.position += 1

    def seek(self, position):
        """The next read() returns this frame of a video, or this picture."""
        position = int(np.clip(position, 0, max(0, self.length - 1)))
        if self.kind == "video":
            if position != self.position + 1:                             # reading on is faster
                self.cap.set(cv.CAP_PROP_POS_FRAMES, position)
            self.position = position - 1
        elif self.kind == "pictures":
            self.position = position

    def close(self):
        if self.camera:
            self.camera.release()
        if self.cap:
            self.cap.release()
