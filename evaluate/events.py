"""T4: robustness events on a scripted synthetic sequence (30 fps, known truth).

    python -m evaluate.events        -> results/t4_events.json

The sequence (frame numbers in the JSON):
  A    paper A, still                       -> frames until TRACK, words found
  out  paper taken away (empty desk) 20 f   -> state LOST, answers kept?
  back paper A again, shifted 60 px         -> frames until TRACK again, answers kept?
  hand a hand over 40 % of the grid, 60 f   -> still TRACK? lines over the hand?
  away desk for 60 f (longer than LOST_FRAMES = 45) -> state SEARCH (forgotten)
  A2   paper A again                        -> found again from the start
  swap paper B put in place of A at once   -> frames until A's answers are dropped and
                                               B's words are found; wrong words shown?
Detection rate (share of frames with a full grid detection) is reported for the whole run.
"""
import json
import os
import cv2 as cv
import numpy as np
from ar_wordsearch.tracker import LOST, SEARCH, TRACK, Tracker
from tests.synth import desk, sheet, true_quad

WORDS_A = ["CAMERA", "PIXEL", "KERNEL"]
WORDS_B = ["FILTER", "CORNER", "ROBOT"]
ALL = WORDS_A + WORDS_B

def with_hand(frame, quad, share=0.4):
    out = frame.copy()
    a, b = quad[0], quad[3]
    poly = np.int32([a - (8, 8), a + (quad[1] - a) * share, b + (quad[2] - b) * share, b + (-8, 8)])
    cv.fillConvexPoly(out, poly, (90, 120, 190))
    return out

def script():
    a = sheet(12, 5, 10, seed=0, words=WORDS_A)
    a_moved = sheet(12, 5, 10, seed=0, words=WORDS_A, shift=(60, 30))
    b = sheet(12, 5, 10, seed=9, words=WORDS_B)
    empty = desk(3)
    hand = with_hand(a_moved, true_quad(5, 10, shift=(60, 30)))
    return [("A", a, 60), ("out", empty, 20), ("back", a_moved, 40), ("hand", hand, 60),
            ("away", empty, 60), ("A2", a, 60), ("swap", b, 90)]

def found_words(t):
    return sorted(w for w, hit in t.found.items() if hit is not None)

def main():
    t = Tracker(ALL, threaded=False)
    log, frame_no = [], 0
    for part, frame, n in script():
        for i in range(n):
            state = t.update(frame)
            log.append({"frame": frame_no, "part": part, "i": i, "state": state,
                        "found": found_words(t)})
            frame_no += 1

    def part_rows(name):
        return [r for r in log if r["part"] == name]

    def first(name, test):
        rows = [r for r in part_rows(name) if test(r)]
        return rows[0]["i"] if rows else None

    a_words = set(WORDS_A) & set(found_words_at(log, "A"))
    summary = {
        "frames_to_track_first_time": first("A", lambda r: r["state"] == TRACK),
        "words_found_A": found_words_at(log, "A"),
        "paper_removed_state": part_rows("out")[-1]["state"],
        "answers_kept_while_lost": part_rows("out")[-1]["found"] == found_words_at(log, "A"),
        "frames_to_recover_same_paper": first("back", lambda r: r["state"] == TRACK),
        "answers_kept_after_recovery": found_words_at(log, "back") == found_words_at(log, "A"),
        "hand_states": sorted({r["state"] for r in part_rows("hand")}),
        "hand_frames_in_track_percent": round(100 * np.mean([r["state"] == TRACK for r in part_rows("hand")]), 1),
        "state_after_long_absence": part_rows("away")[-1]["state"],
        "frames_to_track_after_reset": first("A2", lambda r: r["state"] == TRACK),
        "frames_until_A_answers_dropped_after_swap": first("swap", lambda r: not (set(r["found"]) & a_words)),
        "frames_until_B_words_found": first("swap", lambda r: r["found"] == sorted(WORDS_B)),
        "words_found_B": found_words_at(log, "swap"),
        "frames_showing_A_words_on_paper_B": sum(bool(set(r["found"]) & a_words) for r in part_rows("swap")),
        "detection_percent": t.stats()["detection_percent"],
        "frames": t.frames,
    }
    t.close()
    print(json.dumps(summary, indent=1))
    os.makedirs("results", exist_ok=True)
    with open("results/t4_events.json", "w") as f:
        json.dump({"summary": summary, "log": log}, f, indent=1)

def found_words_at(log, part):
    """Words found at the end of a part of the script."""
    return [r for r in log if r["part"] == part][-1]["found"]

if __name__ == "__main__":
    main()
