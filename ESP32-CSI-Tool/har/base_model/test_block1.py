"""Checks for block 1 that need no recordings."""

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

import block1
import data
import train_block1


def fake_room(seconds, moving, seed=0):
    """Frame times and amplitudes for one link: a fixed pattern plus noise, and a slow swing when moving."""
    g = np.random.default_rng(seed)
    t = 1000 + np.arange(0, seconds, 1 / 37)
    pattern = g.uniform(10, 30, len(data.SUBCARRIERS))
    phase = np.linspace(0, 6, len(data.SUBCARRIERS))
    swing = 0.3 * np.sin(2 * np.pi * 0.8 * t[:, None] + phase) if moving else 0
    return t, (pattern * (1 + swing + 0.02 * g.standard_normal((len(t), len(pattern))))).astype(np.float32)


def test_size():
    net = block1.Block1()
    assert sum(p.numel() for p in net.parameters()) == 64401
    f = net.features(torch.zeros(2, 47, 600))
    assert {k: tuple(v.shape[1:]) for k, v in f.items()} == {"conv1": (48, 300), "conv2": (64, 150), "gru": (96, 150)}


def test_windows_skip_silence():
    t, amp = fake_room(95, False)
    assert len(list(data.windows(t, amp, 1000, 1095))) == 3
    silent = (t < 1012) | (t > 1015)      # 3 s without frames in the second piece
    starts = [s for s, _ in data.windows(t[silent], amp[silent], 1000, 1095)]
    assert starts == [1020, 1050]


def test_room_pattern_and_gain_drop_out():
    x = np.stack([w for _, w in data.windows(*fake_room(30, True), 1000, 1030)])
    other = x * 3 * np.linspace(0.5, 2, x.shape[2])[None, None]
    assert np.abs(data.remove_room(x) - data.remove_room(x * 3)).max() < 1e-4
    assert np.corrcoef(data.remove_room(x).ravel(), data.remove_room(other).ravel())[0, 1] > 0.95


def test_trained_model_on_made_up_rooms():
    nets = block1.load()
    for moving in (False, True):
        x = np.stack([w for _, w in data.windows(*fake_room(60, moving), 1000, 1060)])
        assert ((block1.predict(nets, x) >= 0.5) == moving).all()


def test_reads_recorder_lines():
    head = ",".join(["CSI_DATA", "1A:00", "1A:01", "-60"] + ["0"] * 21)
    iq = " ".join(["3 4"] * 64)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.lines"
        good = [f"{1000 + i / 40}\tport\t{head},[{iq}]" for i in range(400)]
        p.write_text("\n".join(good + ["cut off", f"1010\tport\t{head},[1 2 3]", "1010\tport\tMMWAVE,1,00"]))
        (link, (t, amp)), = data.read_links(p).items()
    assert link == "1A:01" and amp.shape == (400, 47) and np.allclose(amp, 5)


def test_recording_table():
    with open(train_block1.HERE / "block1_recordings.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(float(r["end"]) - float(r["start"]) >= data.SECONDS for r in rows)
    assert all((r["activity"] == "empty") == (r["person"] == "0") for r in rows)


def test_training_learns():
    torch.set_num_threads(1)
    X, person = [], []
    for i in range(24):
        X.append(next(w for _, w in data.windows(*fake_room(30, i % 2, i), 1000, 1030)))
        person.append(i % 2)
    info = {"recording": np.array([f"r{p}" for p in person]), "setup": np.array(["s"] * 24), "person": np.array(person)}
    change = data.remove_room(np.stack(X)).transpose(0, 2, 1).astype(np.float32)
    net = train_block1.train(change, info, np.arange(24), 0, epochs=30)
    assert ((block1.predict([net], np.stack(X)) >= 0.5) == np.array(person)).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
