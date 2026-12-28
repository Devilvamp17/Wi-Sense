"""Train block 1, or test it on a room or setup it has never seen.

    python har/base_model/train_block1.py --recordings <folder> --out block1_new.pt
    python har/base_model/train_block1.py --recordings <folder> --leave-out room
    python har/base_model/train_block1.py --recordings <folder> --leave-out room --shuffle   # null control

<folder> holds the .lines recordings named in block1_recordings.csv, at any depth.
"""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

import block1
import data

HERE = Path(__file__).parent
EPOCHS, BATCH = 18, 64
MOST_PER_RECORDING = 450   # windows of one recording and label, so the 4 h empty night can't swamp the rest


def pick(info, idx, seed):
    """At most MOST_PER_RECORDING windows per recording and label."""
    g = np.random.default_rng(seed)
    keep = []
    for r in np.unique(info["recording"][idx]):
        for y in (0, 1):
            a = idx[(info["recording"][idx] == r) & (info["person"][idx] == y)]
            keep.append(a if len(a) <= MOST_PER_RECORDING else g.choice(a, MOST_PER_RECORDING, replace=False))
    return np.sort(np.concatenate(keep))


def balance(info, idx):
    """Equal weight for person and no person in every setup, and softened by recording length inside them."""
    w = np.zeros(len(idx))
    setup, person, rec = (info[k][idx] for k in ("setup", "person", "recording"))
    for s in np.unique(setup):
        for y in (0, 1):
            a = (setup == s) & (person == y)
            names = np.unique(rec[a])
            for r in names:
                b = a & (rec == r)
                w[b] = 1 / len(names) ** 0.5 / b.sum() ** 0.5
            if a.any():
                w[a] /= w[a].sum()
    return np.clip(w / w.mean(), 0, 6)


def train(change, info, idx, seed, epochs=EPOCHS):
    """change is data.remove_room's output as (windows, subcarriers, steps)."""
    g = np.random.default_rng(seed)
    torch.manual_seed(seed)
    idx = pick(info, idx, seed)
    w = torch.tensor(balance(info, idx), dtype=torch.float32)
    A, Y = change[idx], torch.tensor(info["person"][idx].astype(np.float32))
    net = block1.Block1()
    batches = len(idx) // BATCH + 1
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    rate = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * batches + 1)
    for _ in range(epochs):
        net.train()
        for ix in np.array_split(g.permutation(len(idx)), batches):
            x = A[ix].copy()
            # Receiver noise of random strength. Without it the model fails on weak links in new rooms.
            sd = np.where(g.random(len(ix)) < 0.6, g.uniform(0, 0.04, len(ix)), 0)
            x += g.standard_normal(x.shape, np.float32) * sd[:, None, None].astype(np.float32)
            flip = g.random(len(ix)) < 0.5
            x[flip] = x[flip, ::-1]           # mirror the subcarriers
            flip = g.random(len(ix)) < 0.5
            x[flip] = x[flip, :, ::-1]        # play it backwards
            out = net(torch.from_numpy(data.to_input(x).astype(np.float32).copy()))
            loss = nn.functional.binary_cross_entropy_with_logits(out, Y[ix] * 0.94 + 0.03, reduction="none")
            opt.zero_grad()
            (loss * w[ix]).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            rate.step()
    return net.eval()


def _job(args):
    torch.set_num_threads(1)
    idx, seed, shuffle = args
    info = _job.info
    if shuffle:
        info = dict(info, person=np.random.default_rng([seed, len(idx)]).permutation(info["person"]))
    return train(_job.change, info, idx, seed).state_dict()


def train_all(change, info, jobs, workers):
    """One set of weights per (training windows, seed, mix up the labels?)."""
    _job.change, _job.info = change, info
    if workers == 1:
        return [_job(j) for j in jobs]
    with get_context("fork").Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=1)


def score(p, truth):
    """Share of empty windows called empty, share of person windows called person, and their average."""
    empty, person = (p[truth == 0] < 0.5).mean(), (p[truth == 1] >= 0.5).mean()
    return empty, person, (empty + person) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True, help="folder with the .lines recordings")
    ap.add_argument("--table", default=HERE / "block1_recordings.csv", help="which stretches to use, and their labels")
    ap.add_argument("--out", help="train on everything and save the weights here")
    ap.add_argument("--leave-out", choices=("room", "setup"), help="test on each one in turn, trained on the others")
    ap.add_argument("--shuffle", action="store_true", help="null control: mix up the training labels")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3, help="use 1 on Windows")
    a = ap.parse_args()
    if bool(a.out) == bool(a.leave_out) or (a.shuffle and not a.leave_out):
        ap.error("give either --out or --leave-out; --shuffle goes with --leave-out")

    X, rows = data.load_labelled(a.recordings, a.table, a.workers)
    info = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    change = data.remove_room(X).transpose(0, 2, 1).astype(np.float32)
    print(f"{len(X)} windows of {data.SECONDS} s from {len(set(info['recording']))} recordings")

    if a.out:
        weights = train_all(change, info, [(np.arange(len(X)), s, False) for s in range(a.seeds)], a.workers)
        torch.save({"weights": weights, "recordings": sorted(set(info["recording"].tolist()))}, a.out)
        print("saved", a.out)
        return

    truth = info["person"]
    groups = sorted(set(info[a.leave_out]))
    jobs = [(np.flatnonzero(info[a.leave_out] != g), s, a.shuffle) for g in groups for s in range(a.seeds)]
    weights = train_all(change, info, jobs, a.workers)
    scores = []
    for i, g in enumerate(groups):
        nets = []
        for state in weights[i * a.seeds:(i + 1) * a.seeds]:
            net = block1.Block1()
            net.load_state_dict(state)
            nets.append(net.eval())
        te = np.flatnonzero(info[a.leave_out] == g)
        if a.shuffle:   # every run has its own mixed-up labels, so score each alone
            runs = [score(block1.predict([net], X[te]), truth[te])[2] for net in nets]
            scores += runs
            print(f"{a.leave_out} {g} left out, labels mixed up: runs " + ", ".join(f"{r:.1%}" for r in runs))
            continue
        empty, person, mean = score(block1.predict(nets, X[te]), truth[te])
        scores.append(mean)
        print(f"{a.leave_out} {g} left out: empty right {empty:.1%}, person found {person:.1%}, average {mean:.1%}")
    print(f"mean {np.mean(scores):.1%}")


if __name__ == "__main__":
    main()
