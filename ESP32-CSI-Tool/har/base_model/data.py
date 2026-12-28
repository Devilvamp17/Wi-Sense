"""Raw mesh recordings -> the 30 s Wi-Fi windows that block 1 reads.

A recording is a `.lines` file from mesh_record.py or the activity recorder: one row per line, tab-separated, with
the laptop's Unix time first and the board's text last. Only the CSI_DATA rows are used here.
"""

import csv
from pathlib import Path

import numpy as np

HZ = 20            # steps per second after averaging (the boards deliver about 25 to 40 frames per second)
PIECE = 10         # a window is made of three 10 s pieces, each filled in on its own
PIECES = 3
SECONDS = PIECE * PIECES
MIN_FRAMES = 120   # per piece; fewer means the link was too weak to judge
MAX_GAP = 1.6      # longest silence allowed inside a piece, in seconds

# Positions 0 and 1 hold fixed numbers, 27 to 37 are the unused band edge, 7, 21, 43 and 57 are pilots.
SUBCARRIERS = np.array([i for i in range(2, 64) if not 27 <= i <= 37 and i not in (7, 21, 43, 57)])


def read_links(path):
    """{transmitter: (times, amplitudes)} with one amplitude row per received frame."""
    links = {}
    with open(path, errors="replace") as lines:
        for line in lines:
            f = line.rstrip("\n").split("\t", 2)
            if len(f) != 3 or not f[2].startswith("CSI_DATA,"):
                continue
            head, _, rest = f[2].partition("[")
            head = head.split(",")
            try:
                iq = np.array(rest.partition("]")[0].split(), dtype=np.int16)
                t = float(f[0])
                int(head[3])
            except (IndexError, ValueError, OverflowError):
                continue
            if iq.size != 128 or np.abs(iq).max() > 128 or len(head) < 25:
                continue
            times, amps = links.setdefault(head[2], ([], []))
            times.append(t)
            iq = iq.astype(np.float32)
            amps.append(np.hypot(iq[0::2], iq[1::2])[SUBCARRIERS])
    return {k: (np.array(t), np.stack(a)) for k, (t, a) in links.items() if len(t) >= 200}


def piece(t, amp, start):
    """One 10 s piece as 200 steps x 47 subcarriers, or None when too few frames arrived."""
    i, j = np.searchsorted(t, [start, start + PIECE])
    if j - i < MIN_FRAMES or np.diff(np.r_[start, t[i:j], start + PIECE]).max() > MAX_GAP:
        return None
    n = PIECE * HZ
    step = ((t[i:j] - start) * HZ).astype(int).clip(0, n - 1)
    count = np.bincount(step, minlength=n)
    x = np.zeros((n, amp.shape[1]), np.float32)
    np.add.at(x, step, amp[i:j])
    got = count > 0
    x[got] /= count[got, None]
    if not got.all():   # steps without a frame are drawn between their neighbours
        at = np.interp(np.arange(n), np.flatnonzero(got), np.arange(got.sum()))
        lo = np.floor(at).astype(int)
        w = (at - lo)[:, None]
        have = x[got]
        x = have[lo] * (1 - w) + have[np.minimum(lo + 1, len(have) - 1)] * w
    return x.astype(np.float32)


def windows(t, amp, start, end):
    """Yield (start time, 600 x 47 window) for every 30 s of a stretch that has enough frames."""
    good = []
    for s in np.arange(start, end - PIECE + 1e-6, PIECE):
        x = piece(t, amp, s)
        if x is not None:
            good.append((s, x))
    i = 0
    while i + PIECES <= len(good):
        if abs(good[i + PIECES - 1][0] - good[i][0] - PIECE * (PIECES - 1)) < 0.01:
            yield good[i][0], np.concatenate([x for _, x in good[i:i + PIECES]])
            i += PIECES
        else:
            i += 1


def remove_room(x):
    """Keep only the changes: divide out the receiver's gain, then each subcarrier's level in this window.

    x is (windows, steps, subcarriers). What is left is the relative change, 0 where nothing moves.
    """
    x = x / np.maximum(x.mean(2, keepdims=True), 1e-3)
    return x / np.maximum(x.mean(1, keepdims=True), 0.05) - 1


def to_input(change):
    """Squash large changes; this is the last step before the network."""
    return np.arcsinh(change * 20)


def find_recording(folder, name):
    """A recording is `<name>.lines`, or a folder called `<name>` with one .lines file in it."""
    hits = [p for p in Path(folder).rglob("*.lines") if p.stem == name or p.parent.name == name]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: found {len(hits)} matching .lines files under {folder}")
    return hits[0]


def _load_one(job):
    path, stretches = job
    out = []
    for link, (t, amp) in sorted(read_links(path).items()):
        for row in stretches:
            for s, x in windows(t, amp, float(row["start"]), float(row["end"])):
                out.append((link, s, x, row))
    return out


def load_labelled(folder, table, workers=4):
    """Every labelled window: X (n, 600, 47) and one dict of labels per window."""
    from multiprocessing import Pool

    stretches = {}
    with open(table, newline="") as f:
        for row in csv.DictReader(f):
            stretches.setdefault(row["recording"], []).append(row)
    names = sorted(stretches)
    with Pool(workers) as pool:
        parts = pool.map(_load_one, [(find_recording(folder, n), stretches[n]) for n in names], chunksize=1)
    X, info = [], []
    for part in parts:
        for link, s, x, row in sorted(part, key=lambda p: (p[0], p[1])):
            X.append(x)
            info.append({"recording": row["recording"], "setup": row["setup"], "room": row["room"],
                         "person": int(row["person"]), "activity": row["activity"], "link": link, "time": s})
    return np.stack(X), info
