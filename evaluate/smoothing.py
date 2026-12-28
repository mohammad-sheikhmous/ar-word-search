"""T5: how much pose smoothing removes jitter, and how much lag it adds.

    python -m evaluate.smoothing      (after evaluate.benchmark has written results/t5_track_*.json)

The smoother does not change the tracker, so replaying it on the saved raw corners gives exactly
what it would have drawn live. Extra measurement noise (sigma px) is added to the raw corners to
imitate a real camera, where the tracked corners shake a little even when the paper is still.
"""
import glob
import json
import numpy as np
from ar_wordsearch.overlay import Smoother
from evaluate.benchmark import MOVING, STILL, corner_error

SETTINGS = [None, (0.25, 6.0), (0.25, 3.0), (0.25, 2.0), (0.4, 2.0), (0.5, 1.0)]  # None = off

def replay(frames, setting, sigma, rng):
    s = Smoother()
    if setting:
        s.SLOW, s.FAST_PX = setting
    errors, still = {"still": [], "moving": [], "all": []}, []
    for f in frames:
        if f["raw"] is None:
            s.reset()
            continue
        raw = np.float32(f["raw"]) + rng.normal(0, sigma, (4, 2)).astype(np.float32)
        quad = s.update(raw) if setting else raw
        e = corner_error(quad, np.float32(f["truth"]))
        errors["all"].append(e)
        if f["i"] in STILL:
            errors["still"].append(e)
            still.append(quad)
        if f["i"] in MOVING:
            errors["moving"].append(e)
    out = {k: round(float(np.median(v)), 3) for k, v in errors.items()}
    out["jitter_std_px"] = round(float(np.std(still, axis=0).mean()), 3)
    return out

def main():
    report = {}
    for path in sorted(glob.glob("results/t5_track_*.json")):
        frames = json.load(open(path))
        if frames[0]["truth"] is None:
            continue
        name = path.split("t5_track_")[1][:-5]
        for sigma in (0.0, 0.3, 0.6):
            for setting in SETTINGS:
                key = f"{name} | noise {sigma} | " + ("off" if setting is None else
                                                    f"slow {setting[0]} fast {setting[1]} px")
                report[key] = replay(frames, setting, sigma, np.random.default_rng(0))
                print(key, report[key])
    with open("results/t5_smoothing.json", "w") as f:
        json.dump(report, f, indent=1)

if __name__ == "__main__":
    main()
