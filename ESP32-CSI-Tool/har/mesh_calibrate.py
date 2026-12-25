"""Calibrate every mesh link from an empty-room recording.

    csi_env/bin/python har/mesh_calibrate.py har/recordings/mesh/<ts>_empty.lines
    csi_env/bin/python har/mesh_calibrate.py <empty A> --check <empty B>

Writes ``har/rooms/mesh/profile.json``: per directed link, the empty room's
``effective_rank`` median and robust spread, and the threshold beyond which
the link counts as disturbed.

Why a calibration, and why |deviation|
--------------------------------------
Measured 2026-12-01 on ESP-01 (C3) <- ESP-02 (ESP32): empty room median 34.2
(p10-p90 32.9-35.4); with two people moving, median 7.4. People push this
link's rank *down* -- the opposite direction from the router link in room1,
where it rose (3.3 -> 4.0). A detector watching for one direction misses the
other, which is why motion was never reported. Deviation from the link's own
empty baseline, in either direction, covers both.

``--check`` replays a *second* empty recording against the new calibration and
reports how often it would claim activity. That is the null control
(docs/METHODS.md section 1): a threshold that fires on an empty room is
measuring the session, not people.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import numpy as np

import mmwave
from mesh_engine import MeshEngine, N_FRAMES, STEP_S, RADAR_PCTL, RADAR_WIN_MIN, RADAR_WIN_S, radar_score

HERE = pathlib.Path(__file__).resolve().parent
PROFILE = HERE / "rooms" / "mesh" / "profile.json"
MIN_THRESHOLD = 4.0      # robust sigmas; never tighter than this
THRESHOLD_MARGIN = 2.0   # x the empty room's own 99.5th-percentile deviation
RADAR_MIN_THRESHOLD = 6.0
RADAR_MARGIN = 2.0       # x the empty room's own worst radar window
RADAR_MIN_WINDOWS = 15   # 6 s windows, 3 s apart: about 50 s of empty room


def radar_windows(rows: list) -> np.ndarray:
    """RADAR_PCTL-th percentile gate energy per RADAR_WIN_S window (half overlap), local reports only.

    Must compute exactly what MeshEngine.radar_calibrated_score does."""
    rep = [(t, r.energy) for t, _p, line in rows if line.startswith("MMWAVE,")
           for r in [mmwave.parse_line(line)] if r is not None and r.source is None]
    if not rep:
        return np.empty((0, 16))
    t = np.array([x[0] for x in rep])
    e = np.array([x[1] for x in rep], float)
    out, start = [], t[0]
    while start + RADAR_WIN_S <= t[-1]:
        m = (t >= start) & (t < start + RADAR_WIN_S)
        if m.sum() >= RADAR_WIN_MIN:
            out.append(np.percentile(e[m], RADAR_PCTL, axis=0))
        start += RADAR_WIN_S / 2
    return np.array(out)


def build_radar(recordings: list) -> dict | None:
    """Empty-room radar baseline: per-gate median and robust spread of energy."""
    w = [radar_windows(rows) for rows in recordings]
    return radar_baseline(np.vstack([x for x in w if len(x)]) if any(len(x) for x in w) else np.empty((0, 16)))


def radar_baseline(w: np.ndarray) -> dict | None:
    """The baseline itself, from windows as made by ``radar_windows``."""
    if len(w) < RADAR_MIN_WINDOWS:
        return None
    med = np.median(w, axis=0)
    mad = 1.4826 * np.median(np.abs(w - med), axis=0) + 1.0
    cal = {"median": [round(float(x), 2) for x in med], "mad": [round(float(x), 2) for x in mad],
           "window_s": RADAR_WIN_S, "percentile": RADAR_PCTL, "windows": int(len(w))}
    worst = max(radar_score(x, cal) for x in w)
    cal["empty_max_score"] = round(worst, 2)
    cal["threshold"] = round(max(RADAR_MIN_THRESHOLD, RADAR_MARGIN * worst), 2)
    return cal


def check_radar(cal: dict, rows: list) -> dict | None:
    w = radar_windows(rows)
    if cal is None or not len(w):
        return None
    s = np.array([radar_score(x, cal) for x in w])
    return {"windows": int(len(s)), "false_present_pct": round(100.0 * float(np.mean(s >= cal["threshold"])), 2),
            "max_score": round(float(s.max()), 2)}


def read_recording(path) -> list:
    """[(unix time, port, line)] from a mesh_record.py file."""
    out = []
    for raw in open(path):
        if raw.startswith("#"):
            continue
        t, port, line = raw.rstrip("\n").split("\t", 2)
        out.append((float(t), port, line))
    return out


def replay(rows: list, engine: MeshEngine, on_step=None) -> None:
    """Feed a recording through the engine at the live cadence."""
    if not rows:
        return
    next_step = rows[0][0] + STEP_S
    for t, port, line in rows:
        while t >= next_step:
            engine.step(next_step)
            if on_step:
                on_step(engine, next_step)
            next_step += STEP_S
        engine.feed_line(line, port, now=t)


def link_ranks(rows: list) -> dict:
    """{(rx, tx, channel): [effective_rank per step]} with no calibration applied."""
    eng = MeshEngine(expected_nodes=2)
    ranks: dict = {}

    def grab(e, _t):
        for key, link in e.links.items():
            if link.rank is not None and e.links[key].last_t >= _t - 1.0:
                ranks.setdefault((*key, link.channel), []).append(link.rank)

    replay(rows, eng, grab)
    return ranks


def build(rows: list, source: str) -> dict:
    return build_from_ranks(link_ranks(rows), source)


def build_from_ranks(ranks: dict, source: str) -> dict:
    links = {}
    for (rx, tx, channel), r in ranks.items():
        r = np.asarray(r)
        if len(r) < 60:              # under 30 s of windows: not enough to trust
            continue
        median = float(np.median(r))
        spread = max(float(1.4826 * np.median(np.abs(r - median))), 0.05)
        dev = np.abs(r - median) / spread
        threshold = max(MIN_THRESHOLD, THRESHOLD_MARGIN * float(np.percentile(dev, 99.5)))
        links[f"{rx}|{tx}"] = {
            "median": round(median, 4), "spread": round(spread, 4),
            "p01": round(float(np.percentile(r, 1)), 3), "p99": round(float(np.percentile(r, 99)), 3),
            "empty_max_dev": round(float(dev.max()), 2), "threshold": round(threshold, 2),
            "windows": int(len(r)),
            "channel": channel,   # a calibration is only valid on its own channel
        }
    return {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "recording": pathlib.Path(source).name,
        "feature": "effective_rank", "frames": N_FRAMES,
        "rule": "link active when |rank - median| / spread >= threshold",
        "links": links,
    }


def check(profile: dict, rows: list) -> dict:
    """False-activity rate on another empty recording (the null control)."""
    out = {}
    for (rx, tx, channel), r in link_ranks(rows).items():
        cal = profile["links"].get(f"{rx}|{tx}")
        if not cal or cal.get("channel") != channel:
            continue
        dev = np.abs(np.asarray(r) - cal["median"]) / cal["spread"]
        out[f"{rx}|{tx}"] = {
            "windows": int(len(dev)),
            "median_shift_sigma": round(float((np.median(r) - cal["median"]) / cal["spread"]), 2),
            "false_active_pct": round(100.0 * float(np.mean(dev >= cal["threshold"])), 2),
            "max_dev": round(float(dev.max()), 2),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="+",
                    help="empty-room .lines file(s); several are pooled into one calibration")
    ap.add_argument("--check", help="a second empty recording, scored against the new calibration")
    ap.add_argument("--out", default=str(PROFILE))
    ap.add_argument("--dry-run", action="store_true", help="print, do not write the profile")
    args = ap.parse_args(argv)

    for rec in args.recording:
        if "empty" not in pathlib.Path(rec).name:
            print(f"warning: {rec} does not say 'empty'; calibrate only from an empty room",
                  file=sys.stderr)
    # Pooled per recording, not concatenated: replaying one after another
    # would put the gap between them inside a window.
    if len(args.recording) == 1:
        profile = build(read_recording(args.recording[0]), args.recording[0])
    else:
        ranks: dict = {}
        for rec in args.recording:
            for key, r in link_ranks(read_recording(rec)).items():
                ranks.setdefault(key, []).extend(r)
        profile = build_from_ranks(ranks, ", ".join(pathlib.Path(r).name for r in args.recording))
        # cross-validation: each recording against a calibration from the others
        cv = {}
        for i, rec in enumerate(args.recording):
            rest = [r for j, r in enumerate(args.recording) if j != i]
            held = {}
            for other in rest:
                for key, r in link_ranks(read_recording(other)).items():
                    held.setdefault(key, []).extend(r)
            cv[pathlib.Path(rec).name] = check(build_from_ranks(held, "cv"), read_recording(rec))
        profile["cross_validation"] = cv
        for name, res in cv.items():
            for key, c in res.items():
                print(f"cross-check {name}: false activity {c['false_active_pct']:.2f}% "
                      f"of {c['windows']} windows, max deviation {c['max_dev']:.1f} sigma")
    profile["radar"] = build_radar([read_recording(r) for r in args.recording])
    if profile["radar"]:
        r = profile["radar"]
        print(f"radar: {r['windows']} empty windows, worst score {r['empty_max_score']:.1f} "
              f"-> threshold {r['threshold']:.1f}")
        for rec in args.recording if len(args.recording) > 1 else []:
            rest = [read_recording(x) for x in args.recording if x != rec]
            c = check_radar(build_radar(rest), read_recording(rec))
            if c:
                print(f"radar cross-check {pathlib.Path(rec).name}: false presence "
                      f"{c['false_present_pct']:.2f}% of {c['windows']} windows")
    else:
        print("radar: no baseline (under RADAR_MIN_WINDOWS windows of radar reports); engine falls back "
              "to the module's own present flag", file=sys.stderr)
    if not profile["links"]:
        raise SystemExit("error: no link had 30 s of data in that recording")
    for key, cal in profile["links"].items():
        print(f"{key}: empty median {cal['median']:.2f}, spread {cal['spread']:.3f}, "
              f"max deviation {cal['empty_max_dev']:.1f} sigma -> threshold {cal['threshold']:.1f} sigma")
    if args.check:
        profile["null_check"] = {"recording": pathlib.Path(args.check).name,
                                 "links": check(profile, read_recording(args.check))}
        rc = check_radar(profile.get("radar"), read_recording(args.check))
        if rc:
            profile["null_check"]["radar"] = rc
            print(f"null check radar: false presence {rc['false_present_pct']:.2f}% "
                  f"of {rc['windows']} windows (max score {rc['max_score']:.1f})")
        for key, c in profile["null_check"]["links"].items():
            print(f"null check {key}: shift {c['median_shift_sigma']:+.2f} sigma, "
                  f"false activity {c['false_active_pct']:.2f}% of {c['windows']} windows "
                  f"(max deviation {c['max_dev']:.1f} sigma)")
    if not args.dry_run:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(profile, indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
