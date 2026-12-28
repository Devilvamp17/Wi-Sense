#!/usr/bin/env python
"""ESP-Fi HAR: stronger models, chosen without touching the test person.

    lstm_env/bin/python -I har/espfi_v2.py --data "<ESP-Fi-HAR>/Model Code/Data" \
        --windows <espfi_windows.npz from benchmark_espfi.py> --out <dir>

The split is PERSON-disjoint: files are named scenario-participant-activity-
trial, train = participants 2-8 (490 files), test = participant 1 (70 files),
all in scenario 3 (meeting room). Every number below is accuracy on a person
the model has never seen.

Protocol, fixed before any result was seen:
  * Model selection uses leave-one-participant-out cross-validation (LOPO) on
    the 7 training people: 490 out-of-fold predictions, each on an unseen
    person. That estimate is ~3x tighter than the 70-file test (+-4 vs +-11
    points) and is the ONLY thing used to rank models.
  * The test person is scored once per model, after fitting on all 490.
  * Fixed hyperparameters, no search. Stochastic models: LOPO with seed 0,
    test with seeds 0-2.
  * Baseline = the existing pipeline (19 window features, random forest,
    soft vote over the 6 windows of a file).
  * Paired exact McNemar tests against the baseline, on the 490 LOPO files and
    on the 70 test files, Holm-corrected across models.

Models:
  * features "win57": the 19 existing window features, mean/std/max over the
    file's 6 windows (same features, file-level classifier).
  * features "rich": file-level physics features from the relative amplitude:
    PCA over subcarriers (CARM-style), per-component spectrum, autocorrelation
    (rhythm), temporal energy profile (when the motion happens), STFT speed
    profile. Plus win57.
  * classifiers on features: logistic regression, random forest, extra trees,
    XGBoost, LightGBM, HistGradientBoosting.
  * MiniRocket / MultiRocket (random convolution kernels + ridge), as LiteHAR
    applied ROCKET to Wi-Fi HAR, on: z-scored 52 subcarriers (authors'
    normalisation), relative amplitude of 52 subcarriers, top-8 PCA components.
  * Ensemble: hard vote of the 3 best by LOPO accuracy (ties -> the best).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
import time
import warnings

import numpy as np
import scipy.io as sio
from scipy.signal import stft, welch
from scipy.stats import kurtosis, skew

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ACTIVITIES = ["arm_wave", "fall", "jump", "run", "squat", "turn", "walk"]
EPS = 1e-9
FS = 100.0   # nominal: the dataset documents no rate; frequencies are relative


# ---- data -------------------------------------------------------------------

def load_files(root: pathlib.Path, cache: pathlib.Path):
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    A, y, pid, split, ids = [], [], [], [], []
    for sp in ("train_amp", "test_amp"):
        for label, act in enumerate(ACTIVITIES):
            for path in sorted((root / sp / act).glob("*.mat")):
                a = np.asarray(sio.loadmat(path)["CSIamp"], dtype=np.float32)
                if a.shape == (52, 950):
                    a = a.T
                A.append(a)
                y.append(label)
                sc, p, act_id, trial = path.stem.split("-")
                pid.append(int(p))
                split.append(sp)
                ids.append(path.stem)
    d = {"A": np.stack(A), "y": np.array(y), "pid": np.array(pid), "split": np.array(split), "ids": np.array(ids)}
    np.savez(cache, **d)
    return d


def window_table(path: pathlib.Path, ids):
    """Per-window 19 features from benchmark_espfi.py's cache, aligned to files."""
    z = np.load(path)
    F = np.vstack([z["Ftr"], z["Fte"]])
    f = np.concatenate([z["ftr"], z["fte"]]).astype(str)
    rows = {i: np.where(f == i)[0] for i in ids}
    agg = np.stack([np.concatenate([F[rows[i]].mean(0), F[rows[i]].std(0), F[rows[i]].max(0)]) for i in ids])
    return F, f, agg


# ---- features ---------------------------------------------------------------

def acf(x):
    x = x - x.mean()
    n = len(x)
    F = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(F * np.conj(F))[:n]
    return a / (a[0] + EPS)


def relative(A):
    A = A.astype(np.float64)
    mu = A.mean(0)
    return (A - mu) / (np.abs(mu) + EPS)


def pcs(A, k):
    R = relative(A)
    Rc = R - R.mean(0)
    U, S, _ = np.linalg.svd(Rc, full_matrices=False)
    P = U[:, :k] * S[:k]
    for j in range(k):                          # PCA sign is arbitrary: fix it
        if skew(P[:, j]) < 0:
            P[:, j] = -P[:, j]
    return R, Rc, S, P


def rich_features(A) -> dict:
    R, Rc, S, P = pcs(A, 3)
    ev = S ** 2 / ((S ** 2).sum() + EPS)
    f = {f"ev{i}": ev[i] for i in range(5)}
    sd = R.std(0)
    f.update(sd_mean=sd.mean(), sd_max=sd.max(), sd_cv=sd.std() / (sd.mean() + EPS))
    ad = np.abs(np.diff(R, axis=0))
    f.update(ad_mean=ad.mean(), ad_p95=np.percentile(ad.mean(1), 95), ad_ratio=ad.mean() / (sd.mean() + EPS))
    C = np.corrcoef(Rc.T)
    f["corr_mean"] = float(np.nanmean(np.abs(C[np.triu_indices(C.shape[0], 1)])))
    for k in range(3):
        p = P[:, k]
        sdk = p.std() + EPS
        dp = np.diff(p)
        f.update({f"pc{k}_sd": p.std(), f"pc{k}_kurt": kurtosis(p), f"pc{k}_skew": skew(p),
                  f"pc{k}_p99": np.percentile(np.abs(p - p.mean()), 99) / sdk,
                  f"pc{k}_dsd": dp.std() / sdk, f"pc{k}_dkurt": kurtosis(dp),
                  f"pc{k}_zcr": np.mean(np.diff(np.sign(p - p.mean())) != 0)})
        fr, Pw = welch(p, fs=FS, nperseg=256)
        Pw = Pw / (Pw.sum() + EPS)
        for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 51)):
            f[f"pc{k}_bp{lo}"] = Pw[(fr >= lo) & (fr < hi)].sum()
        f.update({f"pc{k}_cent": (fr * Pw).sum(), f"pc{k}_sent": -(Pw * np.log(Pw + EPS)).sum(),
                  f"pc{k}_peakf": fr[Pw.argmax()]})
        a = acf(p)
        for lag in (5, 10, 20, 40, 80, 160):
            f[f"pc{k}_ac{lag}"] = a[lag]
        f[f"pc{k}_acmax"] = a[10:300].max()
        f[f"pc{k}_aclag"] = a[10:300].argmax() + 10
        e = np.array([s.std() for s in np.array_split(p - p.mean(), 10)])
        en = e / (e.sum() + EPS)
        f.update({f"pc{k}_eprof_max": en.max(), f"pc{k}_eprof_argmax": en.argmax() / 9,
                  f"pc{k}_eprof_active": (en > 0.1).sum(), f"pc{k}_eprof_ent": -(en * np.log(en + EPS)).sum(),
                  f"pc{k}_eprof_firstlast": en[:3].sum() - en[-3:].sum()})
        n5 = len(p) // 5
        f[f"pc{k}_step"] = abs(p[-n5:].mean() - p[:n5].mean()) / sdk
    fr, _, Z = stft(P[:, 0], fs=FS, nperseg=64, noverlap=48)
    M = np.abs(Z) ** 2
    tot = M.sum(0)
    cent = (fr[:, None] * (M / (tot + EPS))).sum(0)
    w = tot / (tot.sum() + EPS)
    f.update(stft_cent_wmean=(cent * w).sum(), stft_cent_std=cent.std(),
             stft_cent_p90=np.percentile(cent, 90), stft_energy_peak=tot.max() / (np.median(tot) + EPS))
    return f


def series(A_all, kind):
    if kind == "z52":
        X = np.stack([(a - a.mean()) / (a.std() + 1e-8) for a in A_all])
    elif kind == "rel52":
        X = np.stack([relative(a) for a in A_all])
    elif kind == "pca8":
        X = np.stack([pcs(a, 8)[3] for a in A_all])
    return np.ascontiguousarray(X.transpose(0, 2, 1)).astype(np.float32)   # (n, channels, time)


# ---- models -----------------------------------------------------------------

def feature_model(name, seed):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
    if name == "rf":
        return RandomForestClassifier(n_estimators=1000, max_features="sqrt", n_jobs=-1, random_state=seed)
    if name == "extratrees":
        return ExtraTreesClassifier(n_estimators=1000, max_features="sqrt", n_jobs=-1, random_state=seed)
    if name == "histgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                             colsample_bytree=0.5, tree_method="hist", n_jobs=8, random_state=seed,
                             eval_metric="mlogloss")
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=15, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.5, min_child_samples=10,
                              random_state=seed, verbose=-1, n_jobs=8)
    raise ValueError(name)


def fit_predict_features(name, Xtr, ytr, Xte, seed):
    m = feature_model(name, seed)
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte)).astype(int)


def fit_predict_rocket(kind, Xtr, ytr, Xte, seed):
    from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = (MultiRocket if kind == "multi" else MiniRocket)(random_state=seed, n_jobs=6)
    Ftr = tr.fit_transform(Xtr)
    Fte = tr.transform(Xte)
    clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
    clf.fit(Ftr, ytr)
    return np.asarray(clf.predict(Fte)).astype(int)


def baseline_predict(Fw, fw, train_ids, test_ids, y_of, seed):
    """Existing pipeline: RF on 19 window features, soft vote per file."""
    from sklearn.ensemble import RandomForestClassifier
    tr = np.isin(fw, train_ids)
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    rf.fit(Fw[tr], np.array([y_of[i] for i in fw[tr]]))
    out = []
    for i in test_ids:
        m = fw == i
        out.append(rf.classes_[rf.predict_proba(Fw[m]).mean(0).argmax()])
    return np.array(out).astype(int)


# ---- statistics ---------------------------------------------------------------

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), b, c


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = run
    return out


# ---- main -------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    d = load_files(pathlib.Path(args.data), out / "files.npz")
    A, y, pid, ids = d["A"], d["y"], d["pid"], d["ids"].astype(str)
    is_tr = d["split"].astype(str) == "train_amp"
    y_of = dict(zip(ids, y))
    Fw, fw, win57 = window_table(pathlib.Path(args.windows), ids)
    rich = [rich_features(a) for a in A]
    names = list(rich[0])
    rich = np.array([[r[k] for k in names] for r in rich], dtype=np.float64)
    rich = np.nan_to_num(np.hstack([rich, win57]), nan=0.0, posinf=0.0, neginf=0.0)
    feats = {"win57": win57, "rich": rich}
    print(f"{len(ids)} files ({is_tr.sum()} train / {(~is_tr).sum()} test), rich features {rich.shape[1]}, "
          f"{time.time() - t_start:.0f}s", flush=True)

    tr_idx = np.where(is_tr)[0]
    te_idx = np.where(~is_tr)[0]
    people = sorted(set(pid[tr_idx]))
    configs = [("baseline: RF-19 window soft vote", "base", None)]
    configs += [(f"{c} on win57", "feat", ("win57", c)) for c in ("logreg", "rf", "xgboost", "lightgbm")]
    configs += [(f"{c} on rich", "feat", ("rich", c)) for c in
                ("logreg", "rf", "extratrees", "histgb", "xgboost", "lightgbm")]
    configs += [(f"MiniRocket on {k}", "rocket", ("mini", k)) for k in ("z52", "rel52", "pca8")]
    configs += [("MultiRocket on pca8", "rocket", ("multi", "pca8"))]
    series_cache = {}

    def predict(kind, spec, train, test, seed):
        if kind == "base":
            return baseline_predict(Fw, fw, ids[train], ids[test], y_of, seed)
        if kind == "feat":
            X = feats[spec[0]]
            return fit_predict_features(spec[1], X[train], y[train], X[test], seed)
        if spec[1] not in series_cache:
            series_cache[spec[1]] = series(A, spec[1])
        X = series_cache[spec[1]]
        return fit_predict_rocket(spec[0], X[train], y[train], X[test], seed)

    res = {}
    for label, kind, spec in configs:
        t0 = time.time()
        oof = np.zeros(len(ids), int)
        for p in people:                                   # leave one participant out
            test = tr_idx[pid[tr_idx] == p]
            train = tr_idx[pid[tr_idx] != p]
            oof[test] = predict(kind, spec, train, test, 0)
        ok = oof[tr_idx] == y[tr_idx]
        per_person = [float((oof[tr_idx][pid[tr_idx] == p] == y[tr_idx][pid[tr_idx] == p]).mean()) for p in people]
        tests = [predict(kind, spec, tr_idx, te_idx, s) for s in (0, 1, 2)]
        test_acc = [float((t == y[te_idx]).mean()) for t in tests]
        res[label] = {"lopo_acc": float(ok.mean()), "lopo_ok": ok, "per_person": per_person,
                      "test_acc": test_acc, "test_ok": tests[0] == y[te_idx], "test_pred": tests[0],
                      "lopo_pred": oof[tr_idx]}
        lo, hi = wilson(int(ok.sum()), len(ok))
        print(f"  {label:34s} LOPO {ok.mean():6.1%} [{lo:.0%}-{hi:.0%}]  people {min(per_person):.0%}-"
              f"{max(per_person):.0%} | test {np.mean(test_acc):6.1%} (seeds {', '.join(f'{a:.1%}' for a in test_acc)})"
              f"  {time.time() - t0:.0f}s", flush=True)

    # ensemble of the 3 best by LOPO (selection never sees the test person)
    ranked = sorted((k for k in res if not k.startswith("baseline")), key=lambda k: -res[k]["lopo_acc"])
    top = ranked[:3]

    def vote(preds):
        out = []
        for col in np.array(preds).T:
            c = collections.Counter(col).most_common()
            best = [k for k, n in c if n == c[0][1]]
            out.append(col[0] if col[0] in best else best[0])
        return np.array(out)

    ens_oof = vote([res[k]["lopo_pred"] for k in top])
    ens_te = vote([res[k]["test_pred"] for k in top])
    label = f"ensemble: vote of {' + '.join(top)}"
    res[label] = {"lopo_acc": float((ens_oof == y[tr_idx]).mean()), "lopo_ok": ens_oof == y[tr_idx],
                  "per_person": [float((ens_oof[pid[tr_idx] == p] == y[tr_idx][pid[tr_idx] == p]).mean()) for p in people],
                  "test_acc": [float((ens_te == y[te_idx]).mean())], "test_ok": ens_te == y[te_idx],
                  "test_pred": ens_te, "lopo_pred": ens_oof}

    base = res["baseline: RF-19 window soft vote"]
    others = [k for k in res if not k.startswith("baseline")]
    p_lopo = holm([mcnemar(res[k]["lopo_ok"], base["lopo_ok"])[0] for k in others])
    p_test = holm([mcnemar(res[k]["test_ok"], base["test_ok"])[0] for k in others])

    print(f"\nESP-Fi HAR, person-disjoint. LOPO = 490 files from 7 unseen people (selection); "
          f"test = 70 files from participant 1 (scored once). Chance 14.3%.")
    print(f"{'model':62s} {'LOPO':>6s} {'vs base p':>9s} {'test':>6s} {'vs base p':>9s}")
    rows = sorted(res, key=lambda k: -res[k]["lopo_acc"])
    for k in rows:
        r = res[k]
        if k.startswith("baseline"):
            pl = pt = "-"
        else:
            i = others.index(k)
            pl, pt = f"{p_lopo[i]:.3f}", f"{p_test[i]:.3f}"
        print(f"{k[:62]:62s} {r['lopo_acc']:6.1%} {pl:>9s} {np.mean(r['test_acc']):6.1%} {pt:>9s}")
    best = ranked[0]
    print(f"\nselected by LOPO: {best}")
    print(f"per-person LOPO accuracy, {best}: " + ", ".join(f"P{p} {a:.0%}" for p, a in zip(people, res[best]["per_person"])))
    print(f"per-person LOPO accuracy, baseline: " + ", ".join(f"P{p} {a:.0%}" for p, a in zip(people, base["per_person"])))

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y[tr_idx], res[best]["lopo_pred"], labels=range(7))
    print(f"\nLOPO confusion matrix, {best} (rows true, columns predicted):")
    print("           " + " ".join(f"{a[:6]:>6s}" for a in ACTIVITIES))
    for a, row in zip(ACTIVITIES, cm):
        print(f"  {a:9s}" + " ".join(f"{v:6d}" for v in row) + f"   recall {row[ACTIVITIES.index(a)] / row.sum():.0%}")

    summary = {k: {"lopo_acc": r["lopo_acc"], "lopo_ci95": wilson(int(r["lopo_ok"].sum()), len(r["lopo_ok"])),
                   "per_person": r["per_person"], "test_acc_seeds": r["test_acc"]} for k, r in res.items()}
    for k in others:
        i = others.index(k)
        summary[k]["holm_p_vs_baseline_lopo"] = p_lopo[i]
        summary[k]["holm_p_vs_baseline_test"] = p_test[i]
    (out / "espfi_v2_results.json").write_text(json.dumps({"selected": best, "results": summary,
                                                           "rich_feature_names": names}, indent=1))
    np.savez(out / "espfi_v2_preds.npz", ids_train=ids[tr_idx], ids_test=ids[te_idx], y_train=y[tr_idx],
             y_test=y[te_idx], **{f"lopo__{k}": r["lopo_pred"] for k, r in res.items()},
             **{f"test__{k}": r["test_pred"] for k, r in res.items()})
    print(f"\ndone in {time.time() - t_start:.0f}s; wrote {out}/espfi_v2_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
