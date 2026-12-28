#!/usr/bin/env python
"""Activity recognition on our own mesh, with the method that won on ESP-Fi.

    lstm_env/bin/python -I har/mesh_activity.py --espfi <v2 dir with files.npz> [--save-model <path>]

Reads har/recordings/mesh/*_act_<activity>_p<person>.lines (record with the cued
recorder: 6 activities x 60 s per person). Two tests, fixed before recording:

  A. Transfer: MultiRocket trained on all 560 ESP-Fi files, applied to our
     links. ESP-Fi documents no sample rate, so two guesses are scored, both
     exploratory: frame for frame (950 of our frames), and 100 Hz (9.5 s
     resampled to 950).
  B. Our room: MultiRocket on both links (2 x 52 subcarriers, relative
     amplitude), 8 s windows resampled to 256 points, 2 s hop, the first 3 s of
     each take dropped. Leave-one-person-out: every window of the test person is
     unseen. Pass mark: >= 70% (chance 1/6).

Activity labels describe what one person was asked to do between the boards;
nothing here detects presence, stillness or an empty room.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import csi_pipeline as cp  # noqa: E402

ACTS = ["walk", "run", "jump", "squat", "arm_wave", "turn"]
RX = "1A:D1:F9:37:63:F4"
LINKS = ["1A:B8:15:53:56:90", "1A:E3:34:0A:58:14"]          # ESP-01 -> ESP-02, ESP-03 -> ESP-02
FREQ_ORDER = list(range(38, 64)) + list(range(1, 27))       # subcarriers -26..-1, +1..+26 (FFT layout)
WIN_S, HOP_S, SKIP_S, T = 8.0, 2.0, 3.0, 256
PASS = 0.70


def read_take(path):
    data = {tx: ([], []) for tx in LINKS}
    for line in open(path, encoding="ascii", errors="replace"):
        p = line.rstrip("\n").split("\t", 2)
        if len(p) != 3 or not p[2].startswith("CSI_DATA"):
            continue
        parts = p[2].split(",", 3)
        if parts[1] != RX or parts[2] not in data:
            continue
        f = cp.parse_line(p[2])
        if f is None:
            continue
        data[parts[2]][0].append(float(p[0]))
        data[parts[2]][1].append(np.asarray(f.amplitude, float)[FREQ_ORDER])
    return {tx: (np.array(t), np.array(a)) for tx, (t, a) in data.items() if len(t) > 50}


def relative(a):
    mu = a.mean(0)
    return (a - mu) / (np.abs(mu) + 1e-9)


def resample(t, a, start, dur, n):
    m = (t >= start) & (t < start + dur)
    if m.sum() < 0.4 * dur * 20:                             # under ~8 frames/s: link too thin
        return None
    grid = start + (np.arange(n) + 0.5) * dur / n
    return np.stack([np.interp(grid, t[m], a[m][:, k]) for k in range(a.shape[1])], axis=1)


def windows_ours(take):
    t_all = np.concatenate([take[tx][0] for tx in take])
    t0, t1 = t_all.min() + SKIP_S, t_all.max()
    out = []
    s = t0
    while s + WIN_S <= t1:
        parts = [resample(*take[tx], s, WIN_S, T) for tx in LINKS if tx in take]
        if len(parts) == len(LINKS) and all(p is not None for p in parts):
            out.append(np.concatenate([relative(p).T for p in parts]).astype(np.float32))  # (104, T)
        s += HOP_S
    return out


def windows_transfer(take, mode):
    """Per link, (52, 950) windows in ESP-Fi's shape."""
    out = []
    for tx in LINKS:
        if tx not in take:
            continue
        t, a = take[tx]
        if mode == "frames":
            keep = t >= t.min() + SKIP_S
            a = a[keep]
            for s in range(0, len(a) - 950 + 1, 300):
                out.append(relative(a[s:s + 950]).T.astype(np.float32))
        else:                                                # 100 Hz guess: 9.5 s -> 950 points
            s = t.min() + SKIP_S
            while s + 9.5 <= t.max():
                w = resample(t, a, s, 9.5, 950)
                if w is not None:
                    out.append(relative(w).T.astype(np.float32))
                s += HOP_S
    return out


def rocket_model(seed=0):
    from aeon.transformations.collection.convolution_based import MultiRocket
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return MultiRocket(random_state=seed, n_jobs=6), make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))


def fit(X, y, seed=0):
    tr, clf = rocket_model(seed)
    clf.fit(tr.fit_transform(X), y)
    return tr, clf


def predict(model, X):
    tr, clf = model
    return clf.predict(tr.transform(X))


def confusion(y, p, names):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, p, labels=range(len(names)))
    lines = ["           " + " ".join(f"{n[:6]:>6s}" for n in names)]
    for i, (n, row) in enumerate(zip(names, cm)):
        rec = row[i] / row.sum() if row.sum() else float("nan")
        lines.append(f"  {n:9s}" + " ".join(f"{v:6d}" for v in row) + f"   recall {rec:.0%}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--espfi", help="espfi_v2.py output dir (files.npz) for the transfer test")
    ap.add_argument("--recordings", default=str(HERE / "recordings" / "mesh"))
    ap.add_argument("--save-model", help="if B passes, fit on everything and pickle the model here")
    args = ap.parse_args(argv)
    t_start = time.time()

    takes = collections.defaultdict(dict)                    # person -> activity -> take
    for path in sorted(pathlib.Path(args.recordings).glob("*_act_*_p*.lines")):
        m = re.search(r"_act_(\w+?)_p(\d+)\.lines$", path.name)
        if m and m.group(1) in ACTS:
            takes[int(m.group(2))][m.group(1)] = read_take(path)
    people = sorted(takes)
    print(f"people {people}; takes per person: " + ", ".join(f"P{p} {len(takes[p])}" for p in people))

    # ---- B: our room, leave one person out ----------------------------------
    X, y, who = [], [], []
    for p in people:
        for act, take in takes[p].items():
            w = windows_ours(take)
            X += w
            y += [ACTS.index(act)] * len(w)
            who += [p] * len(w)
    X, y, who = np.stack(X), np.array(y), np.array(who)
    print(f"B: {len(y)} windows of {WIN_S:.0f} s ({X.shape[1]} channels x {X.shape[2]})")
    if len(people) >= 2:
        pred = np.zeros_like(y)
        for p in people:
            te = who == p
            pred[te] = predict(fit(X[~te], y[~te]), X[te])
            print(f"  held-out person P{p}: {(pred[te] == y[te]).mean():.1%} of {te.sum()} windows", flush=True)
        acc = (pred == y).mean()
        print(f"B: leave-one-person-out accuracy {acc:.1%} (chance {1 / len(ACTS):.1%}); pass mark {PASS:.0%} -> "
              f"{'PASS' if acc >= PASS else 'FAIL'}")
        print(confusion(y, pred, ACTS))
        if acc >= PASS and args.save_model:
            import pickle
            model = fit(X, y)
            pickle.dump({"model": model, "acts": ACTS, "links": LINKS, "rx": RX, "win_s": WIN_S, "T": T,
                         "freq_order": FREQ_ORDER, "lopo_acc": float(acc)}, open(args.save_model, "wb"))
            print(f"saved model to {args.save_model}")
    else:
        print("B: needs at least 2 people for leave-one-person-out")

    # ---- A: the ESP-Fi model, transferred ---------------------------------
    if args.espfi:
        import espfi_v2 as v
        d = np.load(pathlib.Path(args.espfi) / "files.npz")
        Xe = v.series(d["A"], "rel52")
        model = fit(Xe, d["y"])
        for mode in ("frames", "100hz"):
            Xa, ya = [], []
            for p in people:
                for act, take in takes[p].items():
                    w = windows_transfer(take, mode)
                    Xa += w
                    ya += [act] * len(w)
            if not Xa:
                continue
            pa = np.array(v.ACTIVITIES)[predict(model, np.stack(Xa))]
            ya = np.array(ya)
            print(f"A ({mode}): ESP-Fi model on {len(ya)} windows of ours: {(pa == ya).mean():.1%} "
                  f"(chance {1 / 7:.1%}); predicted: {dict(collections.Counter(pa).most_common())}")
    print(f"done in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
