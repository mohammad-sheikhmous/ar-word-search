"""Run the whole app loop (read -> track -> draw) on a video and measure it.

    python -m evaluate.benchmark videos/synthetic.mp4 --words words.txt [--show]

Measures (written to results/t5_benchmark_<video>.json):
  * frame time and FPS of the full loop, and the time of every stage
  * full detection rate
  * corner error against the true corners in <video>.json (raw tracker and smoothed overlay)
  * jitter on the still part (frames 30-89) and error while moving (frames 240-299)
Without --show there is no window, so imshow/waitKey (about 1-3 ms) is not included.
"""
import argparse
import json
import os
import time
import cv2 as cv
import numpy as np
from ar_wordsearch.__main__ import start_tracker
from ar_wordsearch.overlay import Overlay
from ar_wordsearch.search import load_words
from ar_wordsearch.tracker import TRACK
from ar_wordsearch.video import Source, Timer

STILL, MOVING = range(30, 90), range(240, 300)

def corner_error(quad, truth):
    """Largest corner distance, trying the 4 corner orders (the order can start anywhere)."""
    return min(float(np.linalg.norm(np.roll(quad, k, axis=0) - truth, axis=1).max())
               for k in range(4))

def summary(values):
    if not values:
        return None
    return {"median": round(float(np.median(values)), 2),
            "p95": round(float(np.percentile(values, 95)), 2), "n": len(values)}

def run(video, words, show=False):
    truth_path = video.rsplit(".", 1)[0] + ".json"
    truth = json.load(open(truth_path))["true_lattice_corners"] if os.path.exists(truth_path) else None
    src, overlay = Source(video), Overlay(words)
    tracker = start_tracker(words, False)[0]                # reads in its own process, as in the app
    stages, frame_ms, rows, fps, last, periods = {}, [], [], 0.0, None, []
    i = 0
    while True:
        t = Timer()
        frame = src.read()
        if frame is None:
            break
        t.lap("read")
        tracker.update(frame)
        t.lap("track")
        view = overlay.draw(frame, tracker, fps)
        t.lap("draw")
        if show:
            cv.imshow("benchmark", view)
            cv.waitKey(1)
            t.lap("show")
        now = time.perf_counter()
        if last is not None:
            periods.append(now - last)
            fps = 1 / max(float(np.median(periods[-30:])), 1e-6)
        last = now
        frame_ms.append(sum(t.ms.values()))
        for k, v in dict(t.ms, **{"track." + k: v for k, v in tracker.ms.items()}).items():
            stages.setdefault(k, []).append(v)
        row = {"i": i, "state": tracker.state}
        if truth and tracker.quad is not None and tracker.state == TRACK:
            row["raw"] = corner_error(np.float32(tracker.quad), np.float32(truth[i]))
            row["smooth"] = corner_error(overlay.quad, np.float32(truth[i]))
            row["raw_quad"], row["smooth_quad"] = tracker.quad.tolist(), overlay.quad.tolist()
        rows.append(row)
        i += 1
    tracker.close()
    src.release()
    cv.destroyAllWindows()
    return tracker, stages, frame_ms, rows

def jitter(rows, key):
    """Std (px) of the corners over the still frames, averaged over the 8 coordinates."""
    quads = [np.float32(r[key]) for r in rows if r["i"] in STILL and key in r]
    return round(float(np.std(quads, axis=0).mean()), 3) if len(quads) > 10 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--words", default="words.txt")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    words = load_words(args.words)
    tracker, stages, frame_ms, rows = run(args.video, words, args.show)
    warm = frame_ms[30:] or frame_ms                       # skip start-up frames
    out = {"video": args.video, "frames": len(rows), "window_shown": args.show,
           "cpu_count": os.cpu_count(),
           "loop_ms": summary(warm), "throughput_frames_per_s_no_window": round(1000 / np.median(warm), 1),
           "stage_ms_median": {k: round(float(np.median(v)), 2) for k, v in stages.items()},
           "stage_ms_p95": {k: round(float(np.percentile(v, 95)), 2) for k, v in stages.items()},
           "states": {s: sum(r["state"] == s for r in rows) for s in {r["state"] for r in rows}},
           "first_track_frame": next((r["i"] for r in rows if r["state"] == TRACK), None),
           "found": sorted(w for w, h in tracker.found.items() if h),
           "tracker": tracker.stats()}
    if any("raw" in r for r in rows):
        out["corner_error_px"] = {
            "all_raw": summary([r["raw"] for r in rows if "raw" in r]),
            "all_smoothed": summary([r["smooth"] for r in rows if "smooth" in r]),
            "still_raw": summary([r["raw"] for r in rows if "raw" in r and r["i"] in STILL]),
            "still_smoothed": summary([r["smooth"] for r in rows if "smooth" in r and r["i"] in STILL]),
            "moving_raw": summary([r["raw"] for r in rows if "raw" in r and r["i"] in MOVING]),
            "moving_smoothed": summary([r["smooth"] for r in rows if "smooth" in r and r["i"] in MOVING])}
        out["jitter_px_std_still"] = {"raw": jitter(rows, "raw_quad"),
                                      "smoothed": jitter(rows, "smooth_quad")}
    os.makedirs("results", exist_ok=True)
    name = os.path.splitext(os.path.basename(args.video))[0]
    with open(f"results/t5_benchmark_{name}.json", "w") as f:
        json.dump(out, f, indent=1)
    # raw tracked corners + truth per frame, for the offline smoothing study
    truth_path = args.video.rsplit(".", 1)[0] + ".json"
    truth = json.load(open(truth_path))["true_lattice_corners"] if os.path.exists(truth_path) else None
    with open(f"results/t5_track_{name}.json", "w") as f:
        json.dump([{"i": r["i"], "raw": r.get("raw_quad"), "truth": truth[r["i"]] if truth else None}
                   for r in rows], f)
    print(json.dumps({k: v for k, v in out.items() if k != "stage_ms_p95"}, indent=1))

if __name__ == "__main__":
    main()
