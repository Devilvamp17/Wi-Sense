"""Ask block 1 about a recording: is a person there, for every 30 s of each Wi-Fi link.

    python har/base_model/predict_block1.py har/recordings/mesh/<recording>.lines
"""

import argparse

import numpy as np

import block1
import data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--weights", default=block1.WEIGHTS)
    a = ap.parse_args()
    nets = block1.load(a.weights)
    print("start,link,probability,person")
    for link, (t, amp) in sorted(data.read_links(a.recording).items()):
        found = list(data.windows(t, amp, t[0], t[-1]))
        if not found:
            continue
        for (start, _), p in zip(found, block1.predict(nets, np.stack([x for _, x in found]))):
            print(f"{start:.0f},{link},{p:.2f},{int(p >= 0.5)}")


if __name__ == "__main__":
    main()
