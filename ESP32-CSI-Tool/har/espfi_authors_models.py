#!/usr/bin/env python
"""The ESP-Fi HAR authors' own deep models, retrained under a strict protocol.

    lstm_env/bin/python -I har/espfi_authors_models.py --data "<ESP-Fi-HAR>/Model Code/Data" \
        --models CNN,LSTM,GRU,ResNet18 --seeds 0 --out <dir>

Re-implements four of the authors' architectures as published in their
ESP_Fi_model.py (MIT licence; transcribed here, not imported, so no downloaded
code runs) and follows their recipe from run.py / util.py / dataset.py: per-sample
z-score over the whole 950 x 52 matrix, batch 4, AdamW (lr 1e-3, weight decay
1e-4), cosine schedule, cross-entropy, 50 epochs (CNN, ResNet18) or 100 (LSTM,
GRU).

Protocol, fixed in advance: train on participants 2-8, report the LAST epoch on
participant 1 (the official test split). Their run.py evaluates the test set
every epoch; that curve is saved too, so the gap between the last epoch and
the best test epoch (a number that would have been chosen on the test set,
and is not a valid result) can be shown.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

ACTIVITIES = ["arm_wave", "fall", "jump", "run", "squat", "turn", "walk"]
EPOCHS = {"CNN": 50, "ResNet18": 50, "MobileNetV3": 50, "EfficientNetLite": 50,
          "Transformer": 100, "GRU": 100, "LSTM": 100}


def load(root: pathlib.Path, split: str):
    X, y, ids = [], [], []
    for label, act in enumerate(ACTIVITIES):
        for path in sorted((root / split / act).glob("*.mat")):
            x = np.asarray(sio.loadmat(path)["CSIamp"], dtype=np.float64)
            if x.shape == (52, 950):
                x = x.T
            x = (x - x.mean()) / (x.std() + 1e-8)          # their per-sample z-score
            X.append(x.reshape(1, 950, 52).astype(np.float32))
            y.append(label)
            ids.append(path.stem)
    return np.stack(X), np.array(y), np.array(ids)


class CNN(nn.Module):
    """Three conv blocks (32/64/128, 3x3, BN, ReLU, 2x2 max-pool) on the 1x950x52
    'image', then 90624 -> 1024 -> 512 -> classes with dropout 0.5."""
    def __init__(self, n):
        super().__init__()
        blocks, c_in = [], 1
        for c in (32, 64, 128):
            blocks += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)]
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Linear(128 * 118 * 6, 1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, n))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=(1, 1), down=None):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU()
        self.down = down

    def forward(self, x):
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(out + (self.down(x) if self.down is not None else x))


class ResNet18(nn.Module):
    """3x3 stem (64, BN, ReLU, 2x2 pool), four stages of two BasicBlocks
    (64, 128, 256, 512; stride (2,1) from stage 2: time only), global pool, fc."""
    def __init__(self, n):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2))
        layers, c_in = [], 64
        for c, stride in ((64, (1, 1)), (128, (2, 1)), (256, (2, 1)), (512, (2, 1))):
            down = None
            if stride != (1, 1) or c_in != c:
                down = nn.Sequential(nn.Conv2d(c_in, c, 1, stride=stride, bias=False), nn.BatchNorm2d(c))
            layers += [BasicBlock(c_in, c, stride, down), BasicBlock(c, c)]
            c_in = c
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(512, n)

    def forward(self, x):
        return self.fc(nn.functional.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))


class GRU(nn.Module):
    """One GRU layer (hidden 128) over all 950 frames; last hidden state -> fc."""
    def __init__(self, n):
        super().__init__()
        self.gru = nn.GRU(52, 128, num_layers=1, batch_first=True)
        self.fc = nn.Linear(128, n)

    def forward(self, x):
        _, h = self.gru(x.squeeze(1))
        return self.fc(h[-1])


class LSTM(nn.Module):
    """One LSTM layer (hidden 128) over every 4th frame; mean over time -> fc."""
    def __init__(self, n):
        super().__init__()
        self.lstm = nn.LSTM(52, 128, num_layers=1, batch_first=True)
        self.fc = nn.Linear(128, n)

    def forward(self, x):
        out, _ = self.lstm(x.squeeze(1)[:, ::4, :])
        return self.fc(out.mean(1))


def make(name: str, n_classes: int):
    return {"CNN": CNN, "ResNet18": ResNet18, "GRU": GRU, "LSTM": LSTM}[name](n_classes)


def predict(net, X, device, bs=16):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(torch.softmax(net(torch.from_numpy(X[s:s + bs]).to(device)), 1).cpu())
    return torch.cat(out).numpy()


def run(name, seed, Xtr, ytr, Xte, yte, device, batch=4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make(name, len(ACTIVITIES)).to(device)
    epochs = EPOCHS[name]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    curve = []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        order = torch.randperm(len(xt), generator=g)
        correct = 0
        for s in range(0, len(order), batch):                # util.py uses 4; README recommends 32 (LSTM) / 64 (GRU)
            b = order[s:s + batch]
            xb, yb = xt[b].to(device), yt[b].to(device)
            opt.zero_grad()
            logits = net(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            correct += int((logits.argmax(1) == yb).sum())
        sched.step()
        test_acc = float((predict(net, Xte, device).argmax(1) == yte).mean())
        curve.append({"epoch": ep + 1, "train_acc": correct / len(xt), "test_acc": test_acc})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    {name} seed {seed} epoch {ep + 1}/{epochs}: train {correct / len(xt):.1%} "
                  f"test {test_acc:.1%}  ({time.time() - t0:.0f}s)", flush=True)
    proba = predict(net, Xte, device)
    n_params = sum(p.numel() for p in net.parameters())
    return proba, curve, n_params, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory holding train_amp/ and test_amp/")
    ap.add_argument("--models", default="CNN,LSTM,GRU,ResNet18")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="mps, cuda or cpu (default: mps if present)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    ap.add_argument("--batch", type=int, default=4, help="util.py uses 4; the README recommends 32 for LSTM, 64 for GRU")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    root = pathlib.Path(args.data)
    Xtr, ytr, _ = load(root, "train_amp")
    Xte, yte, ids = load(root, "test_amp")
    print(f"train {Xtr.shape} test {Xte.shape} device {device}", flush=True)
    for name in args.models.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            proba, curve, n_params, secs = run(name, seed, Xtr, ytr, Xte, yte, device, args.batch)
            last = float((proba.argmax(1) == yte).mean())
            best_train_ep = max(curve, key=lambda c: (c["train_acc"], c["epoch"]))
            best_test = max(c["test_acc"] for c in curve)
            rec = {"model": name, "seed": seed, "batch": args.batch, "params": n_params, "seconds": round(secs),
                   "test_acc_last_epoch": last,
                   "test_acc_at_best_train_epoch": best_train_ep["test_acc"],
                   "max_test_acc_over_epochs_INVALID": best_test, "curve": curve}
            (out / f"{name}_s{seed}.json").write_text(json.dumps(rec))
            np.savez(out / f"{name}_s{seed}.npz", proba=proba, y=yte, ids=ids)
            print(f"  {name} seed {seed}: last epoch {last:.1%} | at best-train epoch "
                  f"{best_train_ep['test_acc']:.1%} | max over epochs {best_test:.1%} (invalid) | "
                  f"{n_params / 1e6:.1f}M params, {secs:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
