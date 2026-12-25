#!/usr/bin/env python
"""Live activity labels from the ESP-Fi-trained MultiRocket model (experimental).

Train once (all 560 ESP-Fi recordings, relative amplitude, 52 subcarriers):

    lstm_env/bin/python -I har/activity_live.py --train <espfi_v2 dir with files.npz> \
        --out har/models/espfi_multirocket.pkl

Then run the dashboard with ``--activity-model har/models/espfi_multirocket.pkl``.
Every 2 s each link into the USB board is classified from its last 9.5 s,
stretched to the 950 samples the model was trained on (ESP-Fi documents no
sample rate; 950 frames at 100 Hz is the guess), and the two links' scores are
averaged.

Limits, stated on the page: the model was trained in another room, on other
boards, at an unknown rate, and has no "empty" or "still" class, so it names
one of its 7 activities even for an empty room. It is shown to be judged, not
trusted; the room state above it is unchanged.
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import pickle
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import csi_pipeline as cp  # noqa: E402

RX = "1A:D1:F9:37:63:F4"
LINK_NAMES = {"1A:B8:15:53:56:90": "ESP-01", "1A:E3:34:0A:58:14": "ESP-03"}
FREQ_ORDER = list(range(38, 64)) + list(range(1, 27))      # subcarriers -26..-1, +1..+26 (FFT layout)


def train(espfi_dir: pathlib.Path, out: pathlib.Path) -> None:
    import espfi_v2 as v
    from aeon.transformations.collection.convolution_based import MultiRocket
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = np.load(espfi_dir / "files.npz")
    X = v.series(d["A"], "rel52")
    t0 = time.time()
    tr = MultiRocket(random_state=0, n_jobs=6)
    clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
    clf.fit(tr.fit_transform(X), d["y"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump({"transformer": tr, "clf": clf, "classes": list(v.ACTIVITIES), "window_s": 9.5,
                     "n_points": 950, "trained_on": "ESP-Fi HAR, all 560 files (8 people, meeting room)",
                     "lopo_acc_espfi": 0.747}, fh)
    print(f"trained on {X.shape} in {time.time() - t0:.0f}s -> {out}")


class LiveActivity:
    def __init__(self, path: str, period: float = 2.0):
        with open(path, "rb") as fh:
            m = pickle.load(fh)
        self.tr, self.clf, self.classes = m["transformer"], m["clf"], list(m["classes"])
        self.win, self.n = float(m["window_s"]), int(m["n_points"])
        self.buf = {tx: collections.deque(maxlen=6000) for tx in LINK_NAMES}
        self.lock = threading.Lock()
        self.result = None
        self.period = period
        self.running = True
        self._scores(np.ones((2, 52, self.n), np.float32))      # compile now for the live shape (2 links)

    def feed(self, line: str, now: float) -> None:
        if not line.startswith("CSI_DATA,"):
            return
        parts = line.split(",", 3)
        if len(parts) < 3 or parts[1] != RX or parts[2] not in self.buf:
            return
        f = cp.parse_line(line)
        if f is None:
            return
        a = np.asarray(f.amplitude, float)[FREQ_ORDER]
        with self.lock:
            self.buf[parts[2]].append((now, a))

    def _scores(self, X):
        return self.clf.decision_function(self.tr.transform(X))

    def classify(self, now: float) -> dict | None:
        with self.lock:
            rows = {tx: [r for r in b if r[0] >= now - self.win] for tx, b in self.buf.items()}
        X, used = [], []
        for tx, rs in rows.items():
            if len(rs) < 0.4 * self.win * 20:                # under ~8 frames/s: too thin to judge
                continue
            t = np.array([r[0] for r in rs])
            a = np.array([r[1] for r in rs])
            grid = now - self.win + (np.arange(self.n) + 0.5) * self.win / self.n
            w = np.stack([np.interp(grid, t, a[:, k]) for k in range(a.shape[1])], axis=1)
            mu = w.mean(0)
            X.append(((w - mu) / (np.abs(mu) + 1e-9)).T.astype(np.float32))
            used.append(tx)
        if not X:
            return None
        s = self._scores(np.stack(X))                        # ridge one-vs-rest scores, one row per link
        order = np.argsort(s.mean(0))[::-1]                  # links averaged; no probability is claimed
        return {"label": self.classes[order[0]], "second": self.classes[order[1]],
                "per_link": {LINK_NAMES[tx]: self.classes[int(row.argmax())] for tx, row in zip(used, s)},
                "window_s": self.win, "t": now,
                "model": "MultiRocket trained on ESP-Fi HAR (another room, other boards)",
                "note": "always names one of 7 activities: it has no empty or still class"}

    def loop(self) -> None:
        while self.running:
            started = time.time()
            try:
                r = self.classify(started)
            except Exception as exc:                          # keep the dashboard alive whatever happens
                r = {"error": f"{type(exc).__name__}: {exc}"}
            with self.lock:
                self.result = r
            time.sleep(max(self.period - (time.time() - started), 0.2))

    def snapshot(self) -> dict | None:
        with self.lock:
            return dict(self.result) if self.result else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="espfi_v2.py output dir holding files.npz")
    ap.add_argument("--out", default=str(HERE / "models" / "espfi_multirocket.pkl"))
    args = ap.parse_args(argv)
    train(pathlib.Path(args.train), pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
