#!/usr/bin/env python
"""Replay real recordings through the live engine to test automatic calibration.

    csi_env/bin/python har/autocal_eval.py [--json results.json]

Recordings are joined end to end into four situations and fed through
MeshEngine line by line, exactly as the dashboard would see them. The engine
never sees a label: labels are used only for scoring. The same new-room replay
is run with a manual calibration for comparison.

Exit code 0 only if every check passes. Needs the 2026-12-24 recordings, which
are not in git.

Not independent evidence: WOBBLE_LIMIT was chosen after looking at these same
recordings, from one room. A second room is the real test; add it to SITUATIONS.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mesh_calibrate as mc  # noqa: E402
from auto_calibrate import GUARD_S, AutoCalibrator  # noqa: E402
from mesh_engine import HOLD_S, MeshEngine  # noqa: E402

DAY = "2026-12-24T"
EMPTY, EMPTY_B, MOVED = "14-51-53_empty", "14-22-39_empty", "15-33-16_empty_two_boards"
WALK, WALK_B, STAND = "16-41-49_one_person_walking", "14-16-16_one_person_walking", "19-18-47_one_person_standing_still"
ALL = 10 ** 6
# situation -> [(recording, from second, to second)]
SITUATIONS = {
    "new room": [(EMPTY, 0, 810), (WALK, 0, ALL), (EMPTY, 810, ALL), (STAND, 0, ALL)],
    "new room, manual calibration": [(EMPTY, 0, 810), (WALK, 0, ALL), (EMPTY, 810, ALL), (STAND, 0, ALL)],
    "board moved": [(EMPTY, 0, 720), (MOVED, 0, ALL)],
    "never empty": [(WALK, 0, 900), (STAND, 0, ALL)],
    "people come and go": [(EMPTY, 0, 90), (WALK_B, 0, ALL), (EMPTY_B, 0, ALL), (STAND, 0, 180),
                           (EMPTY, 90, 210), (WALK, 0, 120), (EMPTY, 210, 510)],
}
GAP_S = 0.05


def load(name: str, start: float, stop: float) -> list:
    rows = mc.read_recording(HERE / "recordings" / "mesh" / f"{DAY}{name}.lines")
    t0 = rows[0][0]
    return [r for r in rows if start <= r[0] - t0 < stop]


def run(situation: str) -> dict:
    manual = "manual" in situation
    parts = [(name, load(name, a, b)) for name, a, b in SITUATIONS[situation]]
    profile = None
    if manual:
        profile = mc.build(parts[0][1], "manual")
        profile["radar"] = mc.build_radar([parts[0][1]])
    engine = MeshEngine(profile=profile, auto=None if manual else AutoCalibrator())
    calibrated_at: list = []
    if engine.auto:
        engine.auto.on_update = lambda p: calibrated_at.append(clock[0])

    clock = [0.0]
    rows, segments, t = [], [], 0.0
    for name, part in parts:                       # one continuous clock
        shift = t - part[0][0]
        rows += [(r[0] + shift, r[1], r[2]) for r in part]
        end = rows[-1][0]
        segments.append({"recording": name, "start": t, "end": end})
        t = end + GAP_S

    steps = []

    def on_step(e, now):
        clock[0] = now
        steps.append((now, e.activity["state"], any(l.event for l in e.links.values()),
                      sum(len(r) for r in e.auto.ranks.values()) if e.auto else 0))

    mc.replay(rows, engine, on_step)
    when = np.array([s[0] for s in steps])
    state = np.array([s[1] for s in steps])
    wifi = np.array([s[2] for s in steps])
    kept = np.array([s[3] for s in steps])
    for s in segments:
        empty = "empty" in s["recording"]
        settle = HOLD_S + 15 if empty else 15       # the engine holds presence after someone leaves
        m = (when >= s["start"] + settle) & (when <= s["end"])
        s["says_someone_pct"] = round(100 * float(np.isin(
            state[m], ["MOVING", "STILL PRESENCE", "RECENT MOTION"]).mean()), 1)
        s["wifi_active_pct"] = round(100 * float(wifi[m].mean()), 1)
        if not empty:
            # anything kept later than GUARD_S into this segment was measured with a person in the room
            inside = (when > s["start"] + GUARD_S + 0.5) & (when <= s["end"])
            s["samples_kept_with_person"] = int(kept[inside].max() - kept[inside].min())
    return {"situation": situation, "segments": segments, "calibrations": len(calibrated_at),
            "calibrated_at": [round(x, 1) for x in calibrated_at],
            "auto": engine.auto.snapshot() if engine.auto else None}


def checks(r: dict) -> list:
    """[(description, passed)]. Limits were fixed before the first run."""
    new, manual = r["new room"], r["new room, manual calibration"]
    moved, never, mixed = r["board moved"], r["never empty"], r["people come and go"]
    seg = lambda res, i: res["segments"][i]
    after_move = [t - seg(moved, 1)["start"] for t in moved["calibrated_at"] if t > seg(moved, 1)["start"]]
    return [
        ("new room: first calibration within 3 minutes",
         bool(new["calibrated_at"]) and new["calibrated_at"][0] <= 180),
        ("new room: empty room called occupied at most 2% of the time", seg(new, 2)["says_someone_pct"] <= 2),
        ("new room: person walking found at least 99%", seg(new, 1)["says_someone_pct"] >= 99),
        ("new room: person standing still found at least 99%", seg(new, 3)["says_someone_pct"] >= 99),
        ("new room: Wi-Fi alone catches walking at least as often as with manual calibration",
         seg(new, 1)["wifi_active_pct"] >= seg(manual, 1)["wifi_active_pct"]),
        ("board moved: noticed", moved["auto"]["moves"] >= 1),
        ("board moved: recalibrated within 3 minutes", bool(after_move) and after_move[0] <= 180),
        ("never empty: never calibrates", never["calibrations"] == 0),
        ("never empty: person found at least 99%", all(s["says_someone_pct"] >= 99 for s in never["segments"])),
        ("come and go: nothing kept while a person was there",
         all(s.get("samples_kept_with_person", 0) == 0 for s in mixed["segments"])),
        ("come and go: still calibrates", mixed["calibrations"] >= 1),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="also write every number here")
    args = ap.parse_args(argv)
    with cf.ProcessPoolExecutor() as pool:
        results = {r["situation"]: r for r in pool.map(run, SITUATIONS)}

    for name, r in results.items():
        print(f"\n{name}: {r['calibrations']} automatic calibrations"
              + (f", first after {r['calibrated_at'][0]:.0f} s" if r["calibrated_at"] else "")
              + (f"; ends '{r['auto']['state']}', moves noticed {r['auto']['moves']}" if r["auto"] else ""))
        for s in r["segments"]:
            print(f"  {s['recording']:36s} says someone is there {s['says_someone_pct']:5.1f}%   "
                  f"Wi-Fi active {s['wifi_active_pct']:5.1f}%")
    print()
    outcome = checks(results)
    for text, ok in outcome:
        print(f"{'PASS' if ok else 'FAIL'}  {text}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(
            {"results": results, "checks": [{"check": t, "passed": bool(ok)} for t, ok in outcome]}, indent=2) + "\n")
    return 0 if all(ok for _, ok in outcome) else 1


if __name__ == "__main__":
    raise SystemExit(main())
