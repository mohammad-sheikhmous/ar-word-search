"""T1: one interface for camera / video file / image folder, plus stage timing."""
import glob, os, sys, threading, time
import cv2 as cv

class Latest:
    """Reads a camera in a background thread and hands out only the newest frame."""
    def __init__(self, cap):
        self.cap, self.frame, self.n, self.seen, self.alive = cap, None, 0, 0, True
        self.new = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.alive:
            ok, frame = self.cap.read()                          # [L7 · cell 20]
            if not ok:
                time.sleep(0.03)
                continue
            with self.new:
                self.frame, self.n = frame, self.n + 1
                self.new.notify()

    def read(self):
        """Wait for a frame not seen yet; None after 1 s without one."""
        with self.new:
            if not self.new.wait_for(lambda: self.n > self.seen, timeout=1.0):
                return None
            self.seen = self.n
            return self.frame

    def stop(self):
        self.alive = False
        self.thread.join(timeout=2.0)

class Source:
    def __init__(self, src):
        self.files, self.cap, self.i, self.latest = None, None, 0, None
        if os.path.isdir(src):                                   # new (not in lectures)
            self.files = sorted(f for f in glob.glob(os.path.join(src, "*"))
                                if f.lower().endswith((".png", ".jpg", ".jpeg")))
        else:                                                    # [L7 · cell 20, 25]
            if src.isdigit() and sys.platform == "win32":         # DirectShow (not in lectures)
                self.cap = cv.VideoCapture(int(src), cv.CAP_DSHOW)  # [L7 · cell 20, 25]
            else:
                self.cap = cv.VideoCapture(int(src) if src.isdigit() else src)  # [L7 · cell 20, 25]
            if src.isdigit():
                self.cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))  # not in lectures
                self.cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
            if not self.cap.isOpened():
                raise IOError(f"cannot open source: {src}")
            if src.isdigit():                 # video files must not skip frames
                self._small_picture_fallback()
                self.latest = Latest(self.cap)

    def _width(self):
        """Width of the picture the camera really gives (the first frames can be empty)."""
        width = 0
        for _ in range(5):
            ok, frame = self.cap.read()                          # [L7 · cell 20]
            if ok:
                width = frame.shape[1]
        return width

    def _small_picture_fallback(self):
        """Some webcams (often a laptop's front camera) answer the 1280x720 request with a
        160x120 picture. Then try other formats and stop at the first one that gives at
        least 640 px; if none does, the last one stays and __main__ shows a warning."""
        if self._width() >= 640:
            return
        for fourcc, w, h in (("YUY2", 1280, 720), ("MJPG", 640, 480), ("YUY2", 640, 480)):
            self.cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*fourcc))  # not in lectures
            self.cap.set(cv.CAP_PROP_FRAME_WIDTH, w)  # not in lectures
            self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, h)  # not in lectures
            if self._width() >= 640:
                return

    def read(self):
        if self.latest is not None:
            return self.latest.read()
        if self.cap is not None:
            ok, frame = self.cap.read()                          # [L7 · cell 20]
            return frame if ok else None
        if self.i >= len(self.files):
            return None
        self.i += 1
        return cv.imread(self.files[self.i - 1])                 # [L1 · cell 4]

    def release(self):
        if self.latest is not None:
            self.latest.stop()
        if self.cap is not None:
            self.cap.release()

class Timer:
    """Live per-stage timer (same idea as time_it, [L6 · cell 3], but per frame)."""
    def __init__(self):
        self.ms, self.t = {}, time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.ms[name] = (now - self.t) * 1000
        self.t = now

def next_camera(src, index, count=5):
    """Return (source, index) of the next working camera (new code).
    The current one is released only after another delivers a frame."""
    for step in range(1, count):
        i = (index + step) % count
        new = None
        try:
            new = Source(str(i))
            for _ in range(10):                  # first frames can be empty
                if new.read() is not None:
                    src.release()
                    return new, i
                time.sleep(0.05)
        except (IOError, cv.error) as e:
            print(f"camera {i}: {e}")
        if new is not None:
            new.release()
    print("no other working camera, keeping the current one")
    return src, index
