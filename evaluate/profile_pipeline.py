"""Profile slow frames in the 1280x720 synthetic full-processing loop.

Run: python -m evaluate.profile_pipeline
Capture and GUI latency are excluded; this isolates tracker and AR rendering.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from ar_wordsearch.__main__ import start_tracker
from ar_wordsearch.overlay import Overlay
from tests.synth import sheet


def main():
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER"]
    frame = sheet(10, seed=1, words=words)
    measurements = []
    warmup, count, repeats = 5, 120, 3
    last_tracker = None
    for run in range(repeats):
        tracker, overlay = start_tracker(words, False)[0], Overlay(words)
        try:
            for index in range(warmup + count):
                start = time.perf_counter()
                tracker.update(frame)
                track_ms = (time.perf_counter() - start) * 1000
                draw_start = time.perf_counter()
                overlay.draw(frame, tracker)
                draw_ms = (time.perf_counter() - draw_start) * 1000
                if index >= warmup:
                    measurements.append({"run": run + 1, "frame": index - warmup,
                                         "total_ms": track_ms + draw_ms,
                                         "tracker_ms": track_ms, "overlay_ms": draw_ms,
                                         "tracker_stages_ms": dict(tracker.ms),
                                         "state": tracker.state})
        finally:
            tracker.close()
        last_tracker = tracker
    totals = np.asarray([row["total_ms"] for row in measurements])
    stages = {}
    for key in sorted({k for row in measurements for k in row["tracker_stages_ms"]}):
        values = np.asarray([row["tracker_stages_ms"].get(key, 0.0) for row in measurements])
        stages[key] = {"median_ms": float(np.median(values)),
                       "p95_ms": float(np.percentile(values, 95)),
                       "max_ms": float(values.max()),
                       "frames_over_15ms": int(np.sum(values > 15))}
    slow = sorted(measurements, key=lambda row: row["total_ms"], reverse=True)[:10]
    per_run = {str(run): {"median_ms": float(np.median([r["total_ms"] for r in measurements
                                                         if r["run"] == run])),
                          "p95_ms": float(np.percentile([r["total_ms"] for r in measurements
                                                          if r["run"] == run], 95))}
               for run in range(1, repeats + 1)}
    report = {"input": "tests.synth.sheet(10, seed=1, words=...) repeated as static frames",
              "resolution": [1280, 720], "warmup_frames_excluded_per_run": warmup,
              "repeated_runs": repeats, "measured_frames_per_run": count,
              "measured_frames_total": len(measurements), "cpu_count": os.cpu_count(),
              "per_run": per_run,
              "loop_ms": {"median": float(np.median(totals)),
                          "p95": float(np.percentile(totals, 95)),
                          "max": float(totals.max()),
                          "median_fps": float(1000 / np.median(totals))},
              "stage_ms": stages, "slowest_frames": slow,
              "states": {state: sum(row["state"] == state for row in measurements)
                         for state in sorted({row["state"] for row in measurements})},
              "found_words": sorted(w for w, hits in last_tracker.found.items() if hits)}
    Path("results").mkdir(exist_ok=True)
    Path("results/full_pipeline_profile.json").write_text(json.dumps(report, indent=2),
                                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "slowest_frames"}, indent=2))
    print("slowest frames:", json.dumps(slow, indent=1))


if __name__ == "__main__":
    main()
