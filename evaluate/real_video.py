"""The four real videos: a printed English and a printed Arabic 16x16 sheet, held in the hand.

They are recordings of the window of an older version of this application. While that version
was still searching, its window showed only the camera picture, so those frames are real camera
frames; examples/Videos/clean_frames.json lists them. Its status text is painted over.

  python -m evaluate.real_video           16 separate frames of every video: letters, words and
                                          words that are announced but not on the sheet
  python -m evaluate.real_video --live    whole stretches in real time (30 frames per second, with
                                          the reading process): time to the first word, frame times

Results: results/real_video.json and results/real_video_live.json
"""
import argparse, contextlib, io, json, time
import cv2 as cv
import numpy as np
from ar_wordsearch.grid import detect
from ar_wordsearch.report import straighten
from ar_wordsearch.search import find_all, load_words, search_every, solve
from evaluate.common import load_truth

FOLDER, ARABIC = "examples/Videos/", "examples/Arabic Examples/"
VIDEOS = ("English1", "English2", "Arabic1", "Arabic2")

def sheet(name):
    """(truth, word list, the words that really are on the sheet) of a video."""
    if name.startswith("English"):
        truth, words = load_truth(FOLDER + "truth_english_16.txt"), load_words(FOLDER + "words_english_16.txt")
    else:
        truth, words = load_truth(ARABIC + "truth_arabic_16.txt"), load_words(ARABIC + "arabic_16.txt")
    return truth, words, [w for w in words if on_sheet(w, truth)]

def on_sheet(word, truth):
    return bool(find_all(word, [[[(letter, 1.0)] for letter in row] for row in truth]))

def frames(name, wanted):
    """Yield (number, 1280x720 camera frame) for the wanted frame numbers."""
    video, wanted = cv.VideoCapture(FOLDER + name + ".mp4"), set(wanted)      # [L7 · cell 25]
    for number in range(max(wanted) + 1):
        if not video.grab():
            break
        if number in wanted:
            frame = cv.resize(video.retrieve()[1], (1280, 720), interpolation=cv.INTER_AREA)   # [L1 · cell 18]
            frame[:44, :800] = frame[44:84, :190] = frame[652:] = 90          # text of the old window
            yield number, frame
    video.release()

def near_misses(present, truth, count=12):
    """Words that are NOT on the sheet, but differ from a real word in one letter only."""
    rng, letters, out = np.random.default_rng(5), sorted({c for row in truth for c in row}), []
    for word in present:
        for _ in range(count if len(word) >= 5 else 0):
            k = int(rng.integers(len(word)))
            other = word[:k] + letters[int(rng.integers(len(letters)))] + word[k + 1:]
            if other not in out and not on_sheet(other, truth):
                out.append(other)
    return out

def single_frames(name, numbers):
    """Every frame alone, without tracking and voting."""
    truth, words, present = sheet(name)
    traps = near_misses(present, truth)
    letters, found, wrong, trapped, missed = [], [], 0, 0, 0
    for _, frame in frames(name, numbers):
        grid = detect(frame)
        if grid is None or (grid.rows, grid.cols) != (len(truth), len(truth[0])):
            missed += 1
            continue
        _, cells, hits = solve(straighten(grid)[2], words)
        letters.append(np.mean([[c[0][0] == t for c, t in zip(a, b)] for a, b in zip(cells, truth)]))
        found.append(np.mean([bool(hits[w]) for w in present]))
        wrong += sum(bool(hits[w]) for w in words if w not in present)
        trapped += sum(bool(h) for h in search_every(cells, traps).values())
    return {"video": name, "frames": len(numbers), "grid_not_found": missed,
            "letters_percent": round(100 * float(np.mean(letters)), 1),
            "worst_frame_letters_percent": round(100 * float(np.min(letters)), 1),
            "words_percent": round(100 * float(np.mean(found)), 1), "absent_words_announced": wrong,
            "near_miss_words_announced": trapped, "near_miss_words_tested": len(traps) * len(letters)}

class Playback:
    """Plays frames like a camera: read() gives the newest one, late frames are skipped."""
    def __init__(self, pictures, fps=30):
        self.pictures = [cv.imencode(".jpg", p, [cv.IMWRITE_JPEG_QUALITY, 95])[1] for p in pictures]
        self.fps, self.start, self.number = fps, None, -1

    def read(self):
        self.start = self.start or time.perf_counter()
        while int((time.perf_counter() - self.start) * self.fps) <= self.number:
            time.sleep(.001)
        self.number = int((time.perf_counter() - self.start) * self.fps)
        return cv.imdecode(self.pictures[self.number], 1) if self.number < len(self.pictures) else None

def live(name, stretch, tracker):
    """One clean stretch through the tracker and the overlay, in real time."""
    from ar_wordsearch.overlay import Overlay
    truth, words, present = sheet(name)
    source = Playback([frame for _, frame in frames(name, range(stretch[0], stretch[1] + 1))])
    tracker.reset()
    tracker.frames = tracker.detections = 0
    overlay, ms, first, shown, false = Overlay(words), [], None, [], set()
    while (frame := source.read()) is not None:
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            tracker.update(frame)
        overlay.draw(frame, tracker, 30.0)
        ms.append(1000 * (time.perf_counter() - t0))
        now = {w for w in words if tracker.found.get(w)}
        shown.append(len(now & set(present)))
        false |= now - set(present)
        if first is None and now:
            first = time.perf_counter() - source.start
    if tracker.job is not None:
        tracker.job.result()                                    # finish before the next stretch
    return {"video": name, "stretch": stretch, "seconds": round(len(source.pictures) / source.fps, 1),
            "first_word_s": first and round(first, 1), "words_on_sheet": len(present),
            "words_at_the_end": shown[-1], "words_at_best": max(shown), "false_words": sorted(false),
            "ms_median": round(float(np.median(ms)), 1), "ms_p95": round(float(np.percentile(ms, 95)), 1),
            "ms_longest": round(max(ms), 1), "full_detections_percent": tracker.stats()["detection_percent"]}

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", action="store_true", help="play whole stretches in real time")
    p.add_argument("--video", choices=VIDEOS, help="only this video (nothing is saved)")
    args = p.parse_args()
    with open(FOLDER + "clean_frames.json", encoding="utf-8") as f:
        clean = json.load(f)
    rows, trackers = [], {}
    for name in [args.video] if args.video else VIDEOS:
        if not args.live:
            rows.append(single_frames(name, clean[name]["frames"]))
            print(json.dumps(rows[-1]), flush=True)
            continue
        from ar_wordsearch.__main__ import start_tracker
        language = name[:-1]
        if language not in trackers:
            trackers[language] = start_tracker(sheet(name)[1], False)[0]
        for stretch in clean[name]["stretches"]:
            rows.append(live(name, stretch, trackers[language]))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    for tracker in trackers.values():
        tracker.close()
    if not args.video:
        path = "results/real_video_live.json" if args.live else "results/real_video.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, ensure_ascii=False)
        print("saved", path)

if __name__ == "__main__":
    main()
