#!/usr/bin/env python
"""Figures and derived numbers for the report's ESP-Fi chapter.

    lstm_env/bin/python -I har/espfi_report.py --out <report figures dir>

Reads only saved results (no model is refitted):
  espfi_v2_results.json, espfi_v2_round2.json   accuracies, CIs, per person
  espfi_v2_preds.npz, espfi_v2_round2_lopo.npy  per-file predictions
  espfi_v2_labels.npz                           labels, participant ids
  espfi_authors_lstm.json                       authors' LSTM, three seeds
  models/espfi_multirocket.pkl                  deployed model (feature count)

Writes fig_espfi_models.pdf, fig_espfi_paired.pdf, fig_espfi_confusion.pdf and
prints every number the chapter quotes as JSON.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
NICE = {"arm_wave": "arm wave", "fall": "fall", "jump": "jump", "run": "run",
        "squat": "squat", "turn": "turn", "walk": "walk"}
LABEL = {
    "MultiRocket on rel52": "MultiRocket, relative amplitude",
    "MiniRocket on rel52": "MiniRocket, relative amplitude",
    "logreg on rich": "Logistic regression, file features",
    "lightgbm on rich": "LightGBM, file features",
    "histgb on rich": "HistGradientBoosting, file features",
    "xgboost on rich": "XGBoost, file features",
    "MultiRocket on pca8": "MultiRocket, 8 principal components",
    "MiniRocket on z52": "MiniRocket, z-scored amplitude",
    "rf on rich": "Random forest, file features",
    "extratrees on rich": "Extra trees, file features",
    "MiniRocket on pca8": "MiniRocket, 8 principal components",
    "logreg on win57": "Logistic regression, window features",
    "baseline: RF-19 window soft vote": "Previous pipeline (random forest, 19 features)",
    "xgboost on win57": "XGBoost, window features",
    "lightgbm on win57": "LightGBM, window features",
    "rf on win57": "Random forest, window features",
}
ACCENT, GREY, DARK = "#1f4e79", "#9a9a9a", "#333333"


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar(a_ok, b_ok):
    from scipy.stats import binom
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else min(1.0, 2 * binom.cdf(min(b, c), b + c, 0.5))
    return p, b, c


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
        "legend.fontsize": 7.5, "legend.frameon": False})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for the PDF figures")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    style()
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, f1_score

    res = json.load(open(HERE / "espfi_v2_results.json"))["results"]
    r2 = json.load(open(HERE / "espfi_v2_round2.json"))
    res["MultiRocket on rel52"] = r2["MultiRocket on rel52"]
    lab = np.load(HERE / "espfi_v2_labels.npz")
    acts = [str(a) for a in lab["activities"]]
    preds = np.load(HERE / "espfi_v2_preds.npz")
    y_tr, y_te = preds["y_train"], preds["y_test"]
    pid_tr = lab["pid"][lab["split"].astype(str) == "train_amp"]
    lopo = {k[6:]: preds[k] for k in preds.files if k.startswith("lopo__")}
    lopo["MultiRocket on rel52"] = np.load(HERE / "espfi_v2_round2_lopo.npy")
    lstm = json.load(open(HERE / "espfi_authors_lstm.json"))["runs"]
    lstm_last = [float(r["test_acc_last_epoch"]) for r in lstm]
    lstm_peek = [float(r["max_test_acc_over_epochs_INVALID"]) for r in lstm]

    numbers = {"n_lopo_files": int(len(y_tr)), "n_test_files": int(len(y_te)),
               "people_lopo": sorted(int(p) for p in set(pid_tr))}
    best, base = "MultiRocket on rel52", "baseline: RF-19 window soft vote"
    ok = {k: v == y_tr for k, v in lopo.items()}
    for k in ("MultiRocket on rel52", base, "MiniRocket on rel52", "logreg on rich", "lightgbm on rich"):
        numbers[f"macro_f1_lopo::{k}"] = float(f1_score(y_tr, lopo[k], average="macro"))
    for k in (base, "MiniRocket on rel52", "logreg on rich", "lightgbm on rich", "histgb on rich", "xgboost on rich"):
        p, b, c = mcnemar(ok[best], ok[k])
        numbers[f"mcnemar_best_vs::{k}"] = {"p": p, "best_only_right": b, "other_only_right": c}
    # Every candidate against the previous pipeline: exact McNemar on the 490
    # LOPO files, Holm-adjusted across all candidates (ensembles excluded).
    cands = [k for k in lopo if k != base and not k.startswith("ensemble")]
    raw = {k: mcnemar(ok[k], ok[base])[0] for k in cands}
    holm, run = {}, 0.0
    for i, k in enumerate(sorted(cands, key=lambda c: raw[c])):
        run = max(run, min(1.0, (len(cands) - i) * raw[k]))
        holm[k] = run
    numbers["table"] = {k: {"lopo": res[k]["lopo_acc"], "ci": res[k]["lopo_ci95"],
                            "macro_f1": float(f1_score(y_tr, lopo[k], average="macro")),
                            "p1_mean": float(np.mean(res[k]["test_acc_seeds"])),
                            "p_vs_previous": raw.get(k), "p_holm": holm.get(k)}
                        for k in cands + [base]}
    for k in (best, base):
        cm = confusion_matrix(y_tr, lopo[k], labels=range(len(acts)))
        numbers[f"recall_lopo::{k}"] = {a: float(cm[i, i] / cm[i].sum()) for i, a in enumerate(acts)}
        numbers[f"confusion_lopo::{k}"] = cm.tolist()
    t = res[best]["test_acc_seeds"]
    numbers["best_test_seeds"] = t
    numbers["best_test_wilson_seed0"] = wilson(round(t[0] * 70), 70)
    numbers["baseline_test_seeds"] = res[base]["test_acc_seeds"]
    numbers["lstm_last_epoch"] = lstm_last
    numbers["lstm_peeked_INVALID"] = lstm_peek
    numbers["lstm_params"] = int(lstm[0]["params"])
    numbers["lstm_seconds"] = [int(r["seconds"]) for r in lstm]
    with open(HERE / "models" / "espfi_multirocket.pkl", "rb") as fh:
        m = pickle.load(fh)
    n_feat = m["transformer"].transform(np.ones((1, 52, 950), np.float32)).shape[1]
    ridge = m["clf"][-1]
    numbers["multirocket_features"] = int(n_feat)
    numbers["ridge_alpha"] = float(ridge.alpha_)
    numbers["ridge_weights"] = int(ridge.coef_.size + ridge.intercept_.size)

    # ---- Figure: every model, LOPO with 95% Wilson interval, P1 mean -------
    order = sorted(res, key=lambda k: -res[k]["lopo_acc"])
    order = [k for k in order if not k.startswith("ensemble")]
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    rows = order + ["authors' LSTM"]
    for i, k in enumerate(rows):
        yv = len(rows) - 1 - i
        if k == "authors' LSTM":
            ax.plot([min(lstm_last), max(lstm_last)], [yv, yv], color=GREY, lw=1.0)
            ax.plot(np.mean(lstm_last), yv, "D", mfc="white", mec=DARK, ms=4.2, mew=0.9)
            continue
        col = ACCENT if k == best else (GREY if k == base else DARK)
        lo, hi = res[k]["lopo_ci95"]
        ax.plot([lo, hi], [yv, yv], color=col, lw=1.4 if k == best else 1.0, solid_capstyle="butt")
        ax.plot(res[k]["lopo_acc"], yv, "o", color=col, ms=4.6 if k == best else 3.8)
        ax.plot(np.mean(res[k]["test_acc_seeds"]), yv, "D", mfc="white", mec=col, ms=4.2, mew=0.9)
    ax.axvline(res[base]["lopo_acc"], color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.set_yticks(range(len(rows)))
    names = [LABEL.get(k, k) for k in rows[:-1]] + ["Authors' LSTM (participant 1 only)"]
    ax.set_yticklabels(names[::-1])
    for tl in ax.get_yticklabels():
        if tl.get_text() == LABEL[best]:
            tl.set_color(ACCENT); tl.set_fontweight("bold")
    ax.set_xlim(0.35, 0.86)
    ax.set_xticks(np.arange(0.4, 0.86, 0.05))
    ax.set_xticklabels([f"{x:.0%}" for x in np.arange(0.4, 0.86, 0.05)])
    ax.set_xlabel("Accuracy (seven classes; chance 14.3%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", lw=0.3, color="#dddddd")
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=DARK, marker="o", ms=3.8, lw=1.0, label="Leave-one-participant-out, 490 files, 95% CI"),
                       Line2D([], [], color=DARK, marker="D", mfc="white", ms=4.2, lw=0, label="Participant 1, 70 files (mean of seeds)")],
              loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_espfi_models.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure: paired comparisons, per person and per activity ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.45), gridspec_kw={"wspace": 0.42})
    people = numbers["people_lopo"]
    pb, pm = res[base]["per_person"], res[best]["per_person"]
    labels_p = ["P1 (test)"] + [f"P{p}" for p in people]
    vb = [float(np.mean(res[base]["test_acc_seeds"]))] + pb
    vm = [float(np.mean(res[best]["test_acc_seeds"]))] + pm
    for ax_, lb, b_, m_, title in ((a1, labels_p, vb, vm, "(a) Per participant"),
                                   (a2, [NICE[a] for a in acts],
                                    [numbers[f"recall_lopo::{base}"][a] for a in acts],
                                    [numbers[f"recall_lopo::{best}"][a] for a in acts], "(b) Per activity (recall)")):
        n = len(lb)
        for i in range(n):
            yv = n - 1 - i
            ax_.plot([b_[i], m_[i]], [yv, yv], color="#c8c8c8", lw=1.6, zorder=1)
            ax_.plot(b_[i], yv, "o", color=GREY, ms=4.2, zorder=2)
            ax_.plot(m_[i], yv, "o", color=ACCENT, ms=4.2, zorder=3)
        ax_.set_yticks(range(n))
        ax_.set_yticklabels(lb[::-1])
        ax_.tick_params(axis="y", length=0)
        ax_.set_title(title, loc="left")
        ax_.grid(axis="x", lw=0.3, color="#dddddd")
        ax_.set_axisbelow(True)
    a1.set_xlim(0.38, 0.9)
    a1.axhline(len(labels_p) - 1.5, color="#bbbbbb", lw=0.5, ls=(0, (2, 2)))
    a2.set_xlim(0.0, 1.04)
    for ax_ in (a1, a2):
        ax_.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    a2.legend(handles=[Line2D([], [], color=GREY, marker="o", lw=0, ms=4.2, label="Previous pipeline"),
                       Line2D([], [], color=ACCENT, marker="o", lw=0, ms=4.2, label="MultiRocket")],
              loc="lower left", bbox_to_anchor=(0.0, 0.0))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.12)
    fig.savefig(out / "fig_espfi_paired.pdf")
    plt.close(fig)

    # ---- Figure: confusion matrices, previous pipeline vs MultiRocket -------
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.05), gridspec_kw={"wspace": 0.08})
    for ax_, k, title in ((axes[0], base, "(a) Previous pipeline, 53.9%"), (axes[1], best, "(b) MultiRocket, 74.7%")):
        cm = np.array(numbers[f"confusion_lopo::{k}"])
        frac = cm / cm.sum(1, keepdims=True)
        ax_.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(acts)):
            for j in range(len(acts)):
                if cm[i, j]:
                    ax_.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7.5,
                             color="white" if frac[i, j] > 0.55 else DARK)
        ax_.set_xticks(range(len(acts)))
        ax_.set_xticklabels([NICE[a] for a in acts], rotation=40, ha="right")
        ax_.set_yticks(range(len(acts)))
        ax_.set_yticklabels([NICE[a] for a in acts] if ax_ is axes[0] else [])
        ax_.tick_params(length=0)
        for s in ax_.spines.values():
            s.set_visible(False)
        ax_.set_title(title, loc="left")
    axes[0].set_ylabel("True activity")
    fig.text(0.56, 0.01, "Predicted activity", ha="center", fontsize=8.5)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.92, bottom=0.2)
    fig.savefig(out / "fig_espfi_confusion.pdf")
    plt.close(fig)

    print(json.dumps(numbers, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
