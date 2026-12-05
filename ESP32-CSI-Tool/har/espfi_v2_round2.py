#!/usr/bin/env python
"""Second round on ESP-Fi HAR, added AFTER seeing round 1 (espfi_v2.py).

    lstm_env/bin/python -I har/espfi_v2_round2.py --v2 <espfi_v2 output dir>

Round 1 showed MultiRocket beating MiniRocket by 5.6 points on the PCA input
and MiniRocket doing best on the relative amplitude of all 52 subcarriers.
This round adds the one combination not tried, MultiRocket on rel52, with the
same protocol: leave-one-participant-out on participants 2-8 for selection,
participant 1 scored once, seeds 0-2, exact McNemar against the round-1
baseline predictions. Because it was chosen after round 1, its result is
reported as a second round, not as a pre-registered model.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import espfi_v2 as v  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2", required=True, help="espfi_v2.py output directory (files.npz, espfi_v2_preds.npz)")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.v2)
    d = np.load(out / "files.npz")
    A, y, pid = d["A"], d["y"], d["pid"]
    is_tr = d["split"].astype(str) == "train_amp"
    tr_idx, te_idx = np.where(is_tr)[0], np.where(~is_tr)[0]
    people = sorted(set(pid[tr_idx]))
    prev = np.load(out / "espfi_v2_preds.npz")
    base_lopo = prev["lopo__baseline: RF-19 window soft vote"] == y[tr_idx]
    base_test = prev["test__baseline: RF-19 window soft vote"] == y[te_idx]

    X = v.series(A, "rel52")
    t0 = time.time()
    oof = np.zeros(len(y), int)
    for p in people:
        test = tr_idx[pid[tr_idx] == p]
        train = tr_idx[pid[tr_idx] != p]
        oof[test] = v.fit_predict_rocket("multi", X[train], y[train], X[test], 0)
        print(f"  fold P{p} done ({time.time() - t0:.0f}s)", flush=True)
    ok = oof[tr_idx] == y[tr_idx]
    per_person = [float(ok[pid[tr_idx] == p].mean()) for p in people]
    tests = [v.fit_predict_rocket("multi", X[tr_idx], y[tr_idx], X[te_idx], s) for s in (0, 1, 2)]
    test_acc = [float((t == y[te_idx]).mean()) for t in tests]
    p_lopo = v.mcnemar(ok, base_lopo)[0]
    p_test = v.mcnemar(tests[0] == y[te_idx], base_test)[0]
    lo, hi = v.wilson(int(ok.sum()), len(ok))
    print(f"MultiRocket on rel52: LOPO {ok.mean():.1%} [{lo:.0%}-{hi:.0%}] people "
          f"{', '.join(f'P{p} {a:.0%}' for p, a in zip(people, per_person))}")
    print(f"  test {np.mean(test_acc):.1%} (seeds {', '.join(f'{a:.1%}' for a in test_acc)})")
    print(f"  McNemar vs baseline (unadjusted): LOPO p={p_lopo:.2g}, test p={p_test:.2g}")

    # vote of the 3 best by LOPO across both rounds
    lopo = {k[6:]: prev[k] for k in prev.files if k.startswith("lopo__") and not k.startswith("lopo__ensemble")}
    test = {k[6:]: prev[k] for k in prev.files if k.startswith("test__") and not k.startswith("test__ensemble")}
    lopo["MultiRocket on rel52"], test["MultiRocket on rel52"] = oof[tr_idx], tests[0]
    ranked = sorted((k for k in lopo if not k.startswith("baseline")), key=lambda k: -(lopo[k] == y[tr_idx]).mean())
    top = ranked[:3]

    def vote(preds):
        res = []
        for col in np.array(preds).T:
            c = collections.Counter(col).most_common()
            best = [k for k, n in c if n == c[0][1]]
            res.append(col[0] if col[0] in best else best[0])
        return np.array(res)

    e_lopo = vote([lopo[k] for k in top]) == y[tr_idx]
    e_test = vote([test[k] for k in top]) == y[te_idx]
    print(f"vote of {' + '.join(top)}: LOPO {e_lopo.mean():.1%} (McNemar vs baseline p={v.mcnemar(e_lopo, base_lopo)[0]:.2g}), "
          f"test {e_test.mean():.1%} (p={v.mcnemar(e_test, base_test)[0]:.2g})")
    (out / "espfi_v2_round2.json").write_text(json.dumps({
        "MultiRocket on rel52": {"lopo_acc": float(ok.mean()), "lopo_ci95": [lo, hi], "per_person": per_person,
                                 "test_acc_seeds": test_acc, "mcnemar_p_vs_baseline_lopo": p_lopo,
                                 "mcnemar_p_vs_baseline_test": p_test},
        "ensemble_top3": {"members": top, "lopo_acc": float(e_lopo.mean()), "test_acc": float(e_test.mean())}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
