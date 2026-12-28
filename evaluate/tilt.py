"""T4: largest tilt angle, with true angles from a pinhole camera model (tests/synth.camera_sheet).

    python -m evaluate.tilt          -> results/t4_tilt.json

1. Static: for each tilt (about the horizontal axis = pitch, or the vertical axis = yaw), is the
   grid found, what share of letters is read right from one frame, and what does the tracker's
   rough tilt_deg() say (it ignores perspective, so we check how wrong it is).
2. Tracking: lock on a frontal sheet, then tilt it by 1 degree per frame. Record the angle where
   the tracker stops tracking, and the corner error against the true corners on the way.
"""
import json
import os
import numpy as np
from ar_wordsearch.tracker import TRACK, Tracker
from evaluate.benchmark import corner_error
from evaluate.common import grid_accuracy
from tests.synth import camera_sheet, grid_letters

WORDS = ["CAMERA", "PIXEL", "KERNEL"]

def rough_tilt(quad, n):
    """The tracker's tilt_deg() for a given quad."""
    t = Tracker(WORDS, threaded=False)
    t.quad, t.rows, t.cols = np.float32(quad), n, n
    return round(t.tilt_deg(), 1)

def static(axis):
    rows = []
    for deg in range(0, 85, 5):
        kw = {axis: deg}
        frame, quad = camera_sheet(12, seed=0, words=WORDS, **kw)
        acc, found = grid_accuracy(frame, grid_letters(12, 0, WORDS))
        rows.append({"axis": axis, "true_deg": deg, "grid_found": found,
                     "read_accuracy": round(acc, 4), "tilt_deg_estimate": rough_tilt(quad, 12)})
    return rows

def tracking(axis, step=1.0):
    t = Tracker(WORDS, threaded=False)
    frame, _ = camera_sheet(12, seed=0, words=WORDS)
    for _ in range(12):
        t.update(frame)
    log, lost_at = [], None
    for deg in np.arange(step, 85, step):
        frame, quad = camera_sheet(12, seed=0, words=WORDS, **{axis: float(deg)})
        state = t.update(frame)
        err = corner_error(np.float32(t.quad), quad) if state == TRACK and t.quad is not None else None
        log.append({"deg": float(deg), "state": state, "corner_error_px": None if err is None else round(err, 2)})
        if state != TRACK and lost_at is None:
            lost_at = float(deg)
    good = [r for r in log if r["corner_error_px"] is not None]
    # the first tilt with a larger error ends the usable range, even if later ones are better
    bad = [r["deg"] for r in good if r["corner_error_px"] >= 3]
    usable = [r["deg"] for r in good if not bad or r["deg"] < bad[0]]
    return {"axis": axis, "start_state": "TRACK", "lost_at_deg": lost_at,
            "error_stays_under_3px_up_to_deg": max(usable) if usable else None,
            "log": log}

def main():
    out = {"static": static("pitch") + static("yaw"), "tracking": [tracking("pitch"), tracking("yaw")]}
    for r in out["static"]:
        print(r)
    for r in out["tracking"]:
        print({k: v for k, v in r.items() if k != "log"})
    os.makedirs("results", exist_ok=True)
    with open("results/t4_tilt.json", "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
