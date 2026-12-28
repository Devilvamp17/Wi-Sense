"""Block 1 of the base model: is there a person in the room?

A CNN + GRU with four layers that have weights (64,401 in total). Input is 30 s of one Wi-Fi link, 47 subcarriers x
600 steps, prepared by data.remove_room and data.to_input. Output is one number; its sigmoid is the probability of a
person.

    layer        output
    conv1        48 x 300   48 filters, width 7, batch norm, ReLU, max pool / 2
    conv2        64 x 150   64 filters, width 5, batch norm, ReLU, max pool / 2
    gru          96 x 150   48 units in each direction
    output       1          from the average and the maximum over time
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

import data

WEIGHTS = Path(__file__).with_name("block1.pt")


def conv(inputs, filters, width):
    return nn.Sequential(nn.Conv1d(inputs, filters, width, padding=width // 2, bias=False),
                         nn.BatchNorm1d(filters), nn.ReLU(), nn.MaxPool1d(2))


class Block1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv(len(data.SUBCARRIERS), 48, 7)
        self.conv2 = conv(48, 64, 5)
        self.gru = nn.GRU(64, 48, batch_first=True, bidirectional=True)
        self.output = nn.Linear(2 * 96, 1)
        self.dropout = nn.Dropout(0.3)

    def features(self, x):
        """Every layer's output as (batch, features, time), for the skip connections into blocks 2 and 3."""
        out = {"conv1": self.conv1(x)}
        out["conv2"] = self.conv2(out["conv1"])
        out["gru"] = self.gru(out["conv2"].transpose(1, 2))[0].transpose(1, 2)
        return out

    def forward(self, x):
        h = self.features(x)["gru"]
        return self.output(self.dropout(torch.cat([h.mean(2), h.amax(2)], 1)))[:, 0]


def load(path=WEIGHTS):
    """The trained networks. Training is repeated with different seeds and their answers are averaged."""
    nets = []
    for weights in torch.load(path, weights_only=True)["weights"]:
        net = Block1()
        net.load_state_dict(weights)
        nets.append(net.eval())
    return nets


def predict(nets, X):
    """Probability of a person for raw windows X (n, 600, 47)."""
    p = []
    with torch.no_grad():
        for x in np.array_split(X, len(X) // 128 + 1):
            x = torch.from_numpy(data.to_input(data.remove_room(x)).transpose(0, 2, 1).astype(np.float32).copy())
            p.append(np.mean([torch.sigmoid(net(x)).numpy() for net in nets], axis=0))
    return np.concatenate(p)
