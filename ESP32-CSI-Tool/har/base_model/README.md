# Base model

The base model recognises what a person is doing from Wi-Fi CSI. It is built from three blocks, trained one after
another:

| Block | Question | State |
|---|---|---|
| **1** | Is a person in the room? | **trained, in this folder** |
| 2 | What kind of movement? | not built yet |
| 3 | Which of the 12 activities? | not built yet |

Skip connections will go from block 1 into blocks 2 and 3, not inside block 1. Which layer connects to which is a
hyperparameter that we will search. For that, `Block1.features()` returns the output of every layer.

## Block 1

A CNN + GRU with four layers that have weights, 64,401 in total. It reads 30 seconds of one Wi-Fi link.

```mermaid
flowchart LR
    IN["Wi-Fi CSI, 30 s<br/>47 subcarriers x 600 steps"] --> L1["Layer 1: convolution<br/>48 filters, width 7<br/>max pool / 2"]
    L1 -->|"48 x 300"| L2["Layer 2: convolution<br/>64 filters, width 5<br/>max pool / 2"]
    L2 -->|"64 x 150"| L3["Layer 3: GRU<br/>48 units forward<br/>48 units backward"]
    L3 -->|"96 x 150"| S["Average + maximum<br/>over time"]
    S -->|"192 values"| L4["Layer 4: output"]
    L4 --> OUT["Person or no person"]
```

Before the network, each frame is divided by its mean and each subcarrier by its average over the window. The room's
fixed pattern drops out and only the changes are left. Training adds noise of random strength, so weak links in new
rooms still work.

| File | Purpose |
|---|---|
| `block1.py` | the network, loading the weights, and predicting |
| `train_block1.py` | training, the room-left-out test and the null control |
| `predict_block1.py` | answers for one recording, every 30 s |
| `data.py` | raw `.lines` recordings to model input; blocks 2 and 3 can use it too |
| `block1_recordings.csv` | which stretch of which recording was used, with its room and label |
| `block1.pt` | the trained weights: three runs, whose answers are averaged |
| `test_block1.py` | checks that need no recordings |

### Use

From `ESP32-CSI-Tool/`, with the environment that has PyTorch (`lstm_env`):

```bash
lstm_env/bin/pip install -r har/base_model/requirements.txt

# Is a person there? One line for every 30 s
lstm_env/bin/python har/base_model/predict_block1.py har/recordings/mesh/<recording>.lines

# Train on every recording in the table
lstm_env/bin/python har/base_model/train_block1.py --recordings <folder> --out block1_new.pt

# Test each room with a model that never saw it, then the null control with mixed-up labels
lstm_env/bin/python har/base_model/train_block1.py --recordings <folder> --leave-out room
lstm_env/bin/python har/base_model/train_block1.py --recordings <folder> --leave-out room --shuffle

lstm_env/bin/python har/base_model/test_block1.py
```

The recordings are not in the repository. `<folder>` is searched at any depth for the names in the table. To add a
recording, add its stretches to `block1_recordings.csv`; `start` and `end` are Unix times.

### Results

Each room was left out of training in turn. The answers of three runs are averaged. "Average" counts empty and person
equally. The table has 1,560 windows from 22 recordings of 24 to 28 December 2026, all of one person.

| Room left out | Empty called empty | Person found | Average |
|---|---|---|---|
| Test Room 1 (24 December, three boards) | 88.8% | 100.0% | 94.4% |
| Test Room 2 (25 December, three boards; 27 December, two boards) | 99.6% | 88.0% | 93.8% |
| Test Room 3 (night of 27 December, two boards) | 85.4% | 93.0% | 89.2% |
| **Mean** | | | **92.5%** |

**Null control:** with mixed-up training labels the mean is 50.4% over 15 runs, which is guessing. Single runs range
from 18 to 80%, so one shuffled run alone says little.

`block1.pt` is trained on all three rooms. Training again with the same table gave identical weights (PyTorch 2.16, CPU).

### Limits

- One person only. Two people, a fan, a wall in between and live use are not tested.
- It often misses a person standing 3 m away or sitting still.
- It can't tell a sleeping person from an empty room, so sleep is not in the training table.
- The network and the 30 s window were chosen on these same recordings, so a new room may score a little lower.
- It uses Wi-Fi only. The mmWave radar is not an input yet.
