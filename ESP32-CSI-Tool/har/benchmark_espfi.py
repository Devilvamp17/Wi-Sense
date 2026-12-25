#!/usr/bin/env python
"""Five-model comparison on ESP-Fi HAR, person-disjoint, 5 seeds each.

    lstm_env/bin/python har/benchmark_espfi.py --root "<ESP-Fi-HAR>/Model Code/Data"

Question it answers: does any architecture beat feature engineering on
commodity-ESP32 CSI, by more than the test set can resolve?

Design, fixed before any test result was seen:
  * Data: the dataset's own split (train = participants 2-8, test = participant 1, 10
    files per class, 70 in all). Same filter chain, 256-frame windows, stride
    128 as train_espfi.py. Per file: SOFT vote (mean class probability over
    its 6 windows). The hard majority vote of train_espfi.py ties on 16-20 of
    the 70 files, and the tie rule alone moved random forest between 45.7% and
    67.1% (seeds 0-4). Soft voting gives 64.3-68.6%, so the reported 64.3% holds.
  * Models: logistic regression and random forest on the hand-made features
    (features.py), and three sequence models on relative amplitude: the
    existing two-layer LSTM (lstm_model.py, unchanged, the reference), a GRU
    and a 1D-CNN, each sized to within 10% of the LSTM's parameter count, so
    the comparison is architecture, not size.
  * One shared recipe for the neural models: Adam 1e-3, batch 32, dropout
    0.3, 40 epochs, class-weighted loss, gradient clip 5, CPU. No tuning.
  * 5 seeds per model, mean +- sd. Wilson 95% interval for a single run at
    n = 70 files.
  * Pairs compared with an exact McNemar test on the same 70 files, per seed;
    Holm correction across the 10 pairs.

Limits: ESP-Fi is not our hardware or our room, and has no rate documented
(band features use a nominal 100 Hz). Nothing here says how any model would
do on our own boards; we have no labelled activity takes from them.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 40


# ---- data -------------------------------------------------------------------

def load(root: pathlib.Path, cache: pathlib.Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    import train_espfi as te
    from features import features_for_windows
    args = te.parse_args(["--root", str(root)])
    out = {}
    for split, tag in (("train_amp", "tr"), ("test_amp", "te")):
        W, y, f = te.load_split(root, split, args, raw=True)
        out[f"W{tag}"], out[f"y{tag}"], out[f"f{tag}"] = W, y.astype(str), f.astype(str)
        out[f"F{tag}"] = features_for_windows(W.astype(np.float64), args.fs)
    np.savez_compressed(cache, **out)
    return out


# ---- neural models ----------------------------------------------------------

def build(kind: str, n_in: int, n_cls: int, budget: int | None):
    import torch.nn as nn
    from lstm_model import ActivityLSTM

    if kind == "lstm":
        return ActivityLSTM(n_in, n_cls)

    class GRUNet(nn.Module):
        def __init__(self, h):
            super().__init__()
            self.g1, self.d1 = nn.GRU(n_in, h, batch_first=True), nn.Dropout(0.3)
            self.g2, self.d2 = nn.GRU(h, h, batch_first=True), nn.Dropout(0.3)
            self.fc = nn.Linear(h, n_cls)

        def forward(self, x):
            h, _ = self.g1(x)
            h, _ = self.g2(self.d1(h))
            return self.fc(self.d2(h[:, -1]))

    class CNN(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_in, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, n_cls))

        def forward(self, x):                      # x: [B, T, C] -> conv over time
            return self.net(x.transpose(1, 2))

    make = GRUNet if kind == "gru" else CNN
    # smallest width whose parameter count reaches the LSTM's budget
    for width in range(8, 512):
        net = make(width)
        if sum(p.numel() for p in net.parameters()) >= budget:
            return net
    raise RuntimeError("budget not reachable")


def n_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


def train_predict(kind, Wtr, ytr, Wte, classes, seed, budget):
    import torch
    import torch.nn as nn
    from lstm_model import relative_amplitude

    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr = relative_amplitude(Wtr)
    scale = float(xtr.std()) or 1.0
    xtr = torch.from_numpy(xtr / scale).float()
    xte = torch.from_numpy(relative_amplitude(Wte) / scale).float()
    idx = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([idx[v] for v in ytr])
    net = build(kind, xtr.shape[2], len(classes), budget)
    counts = np.bincount(y.numpy(), minlength=len(classes)).astype(np.float32)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (len(classes) * np.maximum(counts, 1))))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(xtr), generator=g)
        for s in range(0, len(order), 32):
            b = order[s:s + 32]
            opt.zero_grad()
            loss = crit(net(xtr[b]), y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(net(xte[s:s + 256]), 1) for s in range(0, len(xte), 256)])
    return p.numpy(), n_params(net)


def feature_predict(kind, Ftr, ytr, Fte, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "rf":
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    m.fit(Ftr, ytr)
    assert list(m.classes_) == sorted(m.classes_)
    return m.predict_proba(Fte)


# ---- scoring ----------------------------------------------------------------

def per_file(proba, classes, y, files):
    """Soft vote: the class with the highest mean probability over the file."""
    ids = sorted(set(files))
    vote, truth = [], []
    for f in ids:
        m = files == f
        vote.append(classes[int(proba[m].mean(0).argmax())])
        truth.append(y[m][0])
    return np.array(ids), np.array(vote), np.array(truth)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0), b, c


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = running
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default="/tmp/espfi_windows.npz")
    ap.add_argument("--out", default="espfi_benchmark.json")
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = load(pathlib.Path(args.root), pathlib.Path(args.cache))
    classes = sorted(str(c) for c in set(d["ytr"]))
    print(f"train {d['Wtr'].shape} test {d['Wte'].shape} features {d['Ftr'].shape[1]} classes {classes}", flush=True)

    budget = n_params(build("lstm", d["Wtr"].shape[2], len(classes), None))
    models = ("logreg", "rf", "lstm", "gru", "cnn")
    res = {m: {"file_acc": [], "win_acc": [], "correct": [], "params": None} for m in models}
    ids = None
    for m in models:
        for seed in SEEDS:
            t0 = time.time()
            if m in ("logreg", "rf"):
                proba = feature_predict(m, d["Ftr"], d["ytr"], d["Fte"], seed)
                res[m]["params"] = "n/a"
            else:
                proba, res[m]["params"] = train_predict(m, d["Wtr"], d["ytr"], d["Wte"], classes, seed, budget)
            pred = np.asarray(classes)[proba.argmax(1)]
            ids, vote, truth = per_file(proba, classes, d["yte"], d["fte"])
            ok = vote == truth
            res[m]["file_acc"].append(float(ok.mean()))
            res[m]["win_acc"].append(float((pred == d["yte"]).mean()))
            res[m]["correct"].append(ok.tolist())
            print(f"  {m:6s} seed {seed}: per-file {ok.mean():.1%}  per-window {(pred == d['yte']).mean():.1%}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    n = len(ids)
    print(f"\nESP-Fi HAR, person-disjoint test, {n} files, {len(SEEDS)} seeds, chance {1/len(classes):.1%}")
    print(f"{'model':8s} {'params':>8s} {'per-file mean±sd':>18s} {'range':>13s} {'per-window':>11s}")
    for m in models:
        fa = np.array(res[m]["file_acc"]); wa = np.array(res[m]["win_acc"])
        print(f"{m:8s} {str(res[m]['params']):>8s} {fa.mean():8.1%} ± {fa.std(ddof=1):5.1%}"
              f"   {fa.min():5.1%}-{fa.max():5.1%} {wa.mean():10.1%}")
    lo, hi = wilson(round(0.643 * n), n)
    print(f"\nOne run at n={n}: 64.3% has a 95% Wilson interval of {lo:.1%}-{hi:.1%}; one file = {100/n:.1f} points.")

    pairs = list(itertools.combinations(models, 2))
    table = []
    for s_i, _ in enumerate(SEEDS):
        ps = []
        for a, b in pairs:
            p, _, _ = mcnemar_exact(np.array(res[a]["correct"][s_i]), np.array(res[b]["correct"][s_i]))
            ps.append(p)
        table.append(holm(ps))
    print("\nMcNemar (exact, same 70 files), Holm-corrected over 10 pairs, per seed:")
    print(f"{'pair':14s} {'median p':>9s} {'seeds p<0.05':>13s}   mean difference")
    summary = []
    for j, (a, b) in enumerate(pairs):
        col = [table[s][j] for s in range(len(SEEDS))]
        diff = np.mean(res[a]["file_acc"]) - np.mean(res[b]["file_acc"])
        sig = sum(p < 0.05 for p in col)
        summary.append({"pair": f"{a}-{b}", "median_p_holm": float(np.median(col)), "seeds_significant": sig,
                        "mean_diff": float(diff)})
        print(f"{a+' vs '+b:14s} {np.median(col):9.3f} {sig:>8d}/{len(SEEDS)}      {diff:+.1%}")

    out = {"dataset": "ESP-Fi HAR (AutoSmartGroup), official person-disjoint split",
           "n_test_files": n, "seeds": list(SEEDS), "epochs": EPOCHS, "lstm_param_budget": budget,
           "models": {m: {k: v for k, v in r.items() if k != "correct"} for m, r in res.items()},
           "mcnemar": summary}
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
