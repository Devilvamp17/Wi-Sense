#!/usr/bin/env python
"""How often does the engine say empty, moving or still, on the labelled recordings?

    csi_env/bin/python har/state_eval.py [--wifi-only]

Replays each 2026-12-24 recording through MeshEngine and prints the share of
time in each state. Run it before and after changing the engine. Calibrations
come from other recordings, or from the half of a recording that is not scored.

RADAR_SWING_MIN and RSSI_SWING_DB were chosen on these same recordings, and
there is only one standing take: this is a regression test, not proof.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mesh_calibrate as mc  # noqa: E402
from mesh_engine import MeshEngine  # noqa: E402

SETTLE_S = 15.0
EARLY = ["14-07-39_empty", "14-10-09_empty"]
LONG = "14-51-53_empty"
HALF_S = 810.0
TAKES = {  # recording -> (calibration, scored from second, expected state)
    "14-22-39_empty": ("early", SETTLE_S, "EMPTY"),
    "14-25-09_empty": ("early", SETTLE_S, "EMPTY"),
    LONG: ("long", HALF_S, "EMPTY"),
    "14-16-16_one_person_walking": ("early", SETTLE_S, "MOVING"),
    "16-41-49_one_person_walking": ("long", SETTLE_S, "MOVING"),
    "19-18-47_one_person_standing_still": ("long", SETTLE_S, "STILL PRESENCE"),
}


def load(name: str) -> list:
    return mc.read_recording(HERE / "recordings" / "mesh" / f"2026-12-24T{name}.lines")


def calibrate(which: str) -> dict:
    if which == "early":
        parts = [load(n) for n in EARLY]
    else:
        rows = load(LONG)
        parts = [[r for r in rows if r[0] - rows[0][0] < HALF_S]]
    ranks: dict = collections.defaultdict(list)
    for part in parts:
        for key, r in mc.link_ranks(part).items():
            ranks[key] += r
    profile = mc.build_from_ranks(ranks, which)
    profile["radar"] = mc.build_radar(parts)
    return profile


def score(job: tuple) -> dict:
    name, start, profile, wifi_only = job
    rows, states = load(name), []
    if wifi_only:
        rows = [r for r in rows if not r[2].startswith("MMWAVE")]
        profile = {**profile, "radar": None}
    t0 = rows[0][0]
    mc.replay(rows, MeshEngine(profile=profile),
              lambda e, t: states.append(e.activity["state"]) if t - t0 >= start else None)
    return {s: 100 * n / len(states) for s, n in collections.Counter(states).most_common()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wifi-only", action="store_true", help="drop the radar rows")
    args = ap.parse_args(argv)
    with cf.ProcessPoolExecutor() as pool:
        cal = dict(zip(("early", "long"), pool.map(calibrate, ("early", "long"))))
        jobs = [(n, start, cal[c], args.wifi_only) for n, (c, start, _) in TAKES.items()]
        for (name, (_, _, want)), shares in zip(TAKES.items(), pool.map(score, jobs)):
            print(f"{name:36s} should be {want:15s} "
                  + ", ".join(f"{s} {v:.1f}%" for s, v in shares.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
