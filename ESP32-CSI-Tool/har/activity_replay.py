#!/usr/bin/env python
"""Replay mesh recordings through the live activity model, as the server runs it.

    lstm_env/bin/python -I har/activity_replay.py har/recordings/mesh/<ts>_<label>.lines ...

Every 2 s of recording time the model classifies the last 9.5 s of each link
(activity_live.LiveActivity.classify); the share of each label per recording is
printed. This is the transfer test of the report's activity chapter: the
ESP-Fi-trained model applied to our room, boards and link rates.
"""
import collections
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import activity_live as al  # noqa: E402

live = al.LiveActivity(str(pathlib.Path(__file__).resolve().parent / "models" / "espfi_multirocket.pkl"))
for path in sys.argv[1:]:
    for b in live.buf.values():
        b.clear()
    tally, nxt = collections.Counter(), None
    for line in open(path, encoding="ascii", errors="replace"):
        p = line.rstrip("\n").split("\t", 2)
        if len(p) != 3:
            continue
        t = float(p[0])
        live.feed(p[2], t)
        nxt = t + live.win if nxt is None else nxt
        if t >= nxt:
            r = live.classify(t)
            nxt = t + 2.0
            if r:
                tally[r["label"]] += 1
    n = sum(tally.values())
    print(f"{pathlib.Path(path).name:46s} {n:3d} decisions: " + ", ".join(f"{k} {v / n:.0%}" for k, v in tally.most_common()))
