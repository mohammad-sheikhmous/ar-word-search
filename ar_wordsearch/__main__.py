"""The application: python -m ar_wordsearch --source 0 --words words.txt"""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np

from .overlay import Overlay
from .search import load_words, reader
from .tracker import Tracker
from .video import Source, Timer, next_camera

WINDOW = "AR Word Search"
BUTTON = (10, 46, 185, 82)               # the camera button (x1, y1, x2, y2)
KEYS = "keys: q quit | p pause | s snapshot | r reset | d timings | c camera | n next path | b letter numbers"

def start_tracker(words, free_path):
    """Tracker whose letters are read in a process of their own: Python runs only one thread of
    a process at a time, so a reading thread would stop the video for up to a second."""
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"           # the reader uses one core, the others are for the video
    cv.setNumThreads(2)
    tracker = Tracker(words, threaded=False, free_path=free_path)
    tracker.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
    try:
        # load the letter templates before the camera starts
        templates = tracker.pool.submit(reader(words).warm_up).result()
        return tracker, sum(templates)
    except BaseException:
        tracker.close()
        raise

def save_statistics(tracker, templates, periods, first_reads, phases):
    """Numbers of this run: printed, and in more detail in last_run.json."""
    stats = tracker.stats()
    if periods:
        stats["median_fps"] = round(1 / float(np.median(periods)), 1)
    print(stats)
    stats.update(templates=templates, lock_to_first_result_ms=first_reads, phases={})
    for phase, samples in phases.items():
        read, detect, draw, total = np.asarray(samples).T
        stats["phases"][phase] = dict(
            frames=len(total), fps=round(1000 / max(float(total.mean()), .001), 1),
            camera_ms=round(float(read.mean()), 2), detect_ms=round(float(detect.mean()), 2),
            draw_ms=round(float(draw.mean()), 2), p95_frame_ms=round(float(np.percentile(total, 95)), 1))
    with open("last_run.json", "w") as f:
        json.dump(stats, f, indent=1)

def main():
    ap = argparse.ArgumentParser(prog="ar_wordsearch")
    ap.add_argument("--source", default="0", help="camera index, video file or image folder")
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--mirror", action="store_true", help="un-mirror a mirroring webcam")
    ap.add_argument("--debug", action="store_true", default=True, help="show the timings (default)")
    ap.add_argument("--no-debug", dest="debug", action="store_false", help="hide the timings")
    ap.add_argument("--free-path", action="store_true",
                    help="find words along any 8-neighbour path, including turns (B2)")
    ap.add_argument("--width", type=int, default=1280,
                    help="window width in pixels, the height keeps the picture's shape "
                         "(the window can also be resized with the mouse)")
    args = ap.parse_args()
    words = load_words(args.words)
    tracker, templates = start_tracker(words, args.free_path)
    try:
        src = Source(args.source)
    except BaseException:
        tracker.close()
        raise
    print(KEYS)
    overlay = Overlay(words)
    live = args.source.isdigit()
    index = int(args.source) if live else 0
    paused, frame, debug, snapshots, clicked = False, None, args.debug, 0, []
    size, sized = None, False
    periods, last, fps = [], None, 0.0           # time between two frames
    phases, first_reads, ready_at = {}, [], None

    def on_mouse(event, x, y, flags, param):
        x1, y1, x2, y2 = BUTTON
        if event == cv.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
            clicked.append(True)

    try:
        cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
        cv.setMouseCallback(WINDOW, on_mouse)
        while True:
            t = Timer()
            fresh = not paused or frame is None
            if fresh:
                frame = src.read()
                for _ in range(30 if live else 0):
                    if frame is not None:
                        break
                    cv.waitKey(30)  # [L7 · cell 25]
                    frame = src.read()
                if frame is None:
                    print("no frame from source, closing")
                    break
                if args.mirror:
                    frame = cv.flip(frame, 1)
            if frame.shape[:2] != size:
                size = frame.shape[:2]
                print(f"picture size: {size[1]}x{size[0]}")
                if live and size[1] < 1280:
                    print("WARNING: the camera gives less than 1280x720, so the picture is tiny "
                          "and no grid will be found. Close every other program that uses the "
                          "camera (Teams, Zoom, browser tabs, Windows Camera), or press c to "
                          "try another camera.")
            t.lap("read")
            if fresh:
                started = time.perf_counter()
                phase = tracker.state
                if phase == "TRACK" and tracker.job is not None:
                    phase = "TRACK+OCR"
                tracker.update(frame)
                now = time.perf_counter()
                if tracker.state in ("SEARCH", "LOCK", "LOST"):
                    ready_at = None
                elif tracker.state == "READ" and ready_at is None:
                    ready_at = now
                elif tracker.state == "TRACK" and ready_at is not None:
                    first_reads.append(round(1000 * (now - ready_at)))
                    ready_at = None
                if last is not None:
                    periods.append(now - last)
                    fps = 1 / max(float(np.median(periods[-30:])), 1e-6)
                last = now
            t.lap("track")
            view = overlay.draw(frame, tracker, fps, debug, t.ms)
            t.lap("draw")
            if live:
                cv.rectangle(view, BUTTON[:2], BUTTON[2:], (60, 60, 60), -1)
                cv.putText(view, f"Camera {index} (c)", (22, BUTTON[3] - 12),
                           cv.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
                if frame.shape[1] < 1280:
                    cv.putText(view, f"LOW RESOLUTION {frame.shape[1]}x{frame.shape[0]}",
                               (10, BUTTON[3] + 30), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            cv.imshow(WINDOW, view)
            if not sized:
                cv.resizeWindow(WINDOW, args.width, round(args.width * view.shape[0] / view.shape[1]))
                sized = True
            key = cv.waitKey(500 if src.files else 1) & 0xFF
            if fresh:
                phases.setdefault(phase, []).append((
                    t.ms["read"], tracker.ms.get("detect", 0), t.ms["draw"],
                    (time.perf_counter() - started) * 1000 + t.ms["read"]))
            if key in (27, ord("q")):
                break
            if live and (clicked or key == ord("c")):
                clicked.clear()
                src, index = next_camera(src, index)
                frame, sized = None, False
            if key == ord("r"):
                tracker.reset()
            if key == ord("d"):
                debug = not debug
            if key == ord("n"):
                overlay.next_path(tracker)
            if key == ord("b"):
                overlay.canvas.show_numbers = not overlay.canvas.show_numbers
            if key == ord("p"):
                paused, last = not paused, None          # a pause is not a slow frame
            if key == ord("s"):
                # raw frame, for accuracy tests (python read_snapshots.py); the time in the
                # name keeps snapshots of an earlier run from being overwritten
                os.makedirs("snapshots", exist_ok=True)
                cv.imwrite(f"snapshots/snapshot_{time.strftime('%H%M%S')}_{snapshots:02d}.png", frame)
                snapshots += 1
    finally:
        save_statistics(tracker, templates, periods, first_reads, phases)
        tracker.close()
        src.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    mp.freeze_support()
    main()
