"""Checks for har/sleep_rule.py with synthetic radar energy (10 readings/s, 16 gates)."""

import numpy as np

import sleep_rule as sr

EMPTY = np.full(16, 100.0)
PERSON_GATE = 3                     # ~2.1-2.8 m


def run(tr, t0, seconds, pattern, present=True, gate=PERSON_GATE, rng=np.random.default_rng(0)):
    """Feed `seconds` of readings. pattern(s) -> energy multiplier at the person's gate."""
    for s in range(seconds):
        level = pattern(s)
        for k in range(10):
            e = EMPTY.copy()
            if present:
                e[gate] += 2000 * level
            e += rng.normal(0, 2, 16)            # sensor noise, far below MOVE_CHANGE
            tr.add(t0 + s + k / 10, e)
        tr.step(t0 + s + 0.95, present)
    return t0 + seconds


still = lambda s: 1.0                                   # lying still: steady echo
walk = lambda s: 1.0 + (1.5 if s % 2 else -0.6)         # big second-to-second swings


def test_still_for_20_min_reads_likely_asleep_from_onset():
    tr = sr.SleepTracker(EMPTY)
    t = run(tr, 0, 60, walk)
    assert tr.state(t, True)["label"] == "AWAKE"
    t = run(tr, t, 19 * 60, still)
    st = tr.state(t, True)
    assert st["label"] == "RESTING" and st["still_s"] > 17 * 60, st
    t = run(tr, t, 3 * 60, still)
    st = tr.state(t, True)
    assert st["label"] == "LIKELY ASLEEP", st
    assert st["asleep_s"] > 20 * 60, st        # dated from the start of the stillness


def test_one_turn_over_keeps_sleep_three_make_it_restless():
    tr = sr.SleepTracker(EMPTY)
    t = run(tr, 0, 21 * 60, still)
    assert tr.state(t, True)["label"] == "LIKELY ASLEEP"
    turn = lambda s: walk(s) if s < 10 else 1.0          # 10 s of tossing, then still
    t = run(tr, t, 120, turn)
    assert tr.state(t, True)["label"] == "LIKELY ASLEEP"
    for _ in range(2):
        t = run(tr, t, 120, turn)
    assert tr.state(t, True)["label"] == "RESTLESS"


def test_getting_up_ends_sleep_and_leaving_reads_away():
    tr = sr.SleepTracker(EMPTY)
    t = run(tr, 0, 21 * 60, still)
    t = run(tr, t, 90, walk)
    assert tr.state(t, True)["label"] == "AWAKE"
    t = run(tr, t, 10, still, present=False)
    assert tr.state(t, False)["label"] == "AWAY"


def test_movement_outside_the_zone_does_not_wake_the_bed():
    tr = sr.SleepTracker(EMPTY, zone_m=(1.4, 2.8))       # gates 2-3
    t = run(tr, 0, 21 * 60, still)
    assert tr.state(t, True)["label"] == "LIKELY ASLEEP"
    # someone walking at ~4.5 m (gate 6): the bed zone does not see it
    t = run(tr, t, 120, walk, gate=6)
    assert tr.state(t, True)["label"] == "LIKELY ASLEEP"
    # the same walking with no zone set wakes the whole-room reading
    room = sr.SleepTracker(EMPTY)
    t = run(room, 0, 21 * 60, still)
    t = run(room, t, 120, walk, gate=6)
    assert room.state(t, True)["label"] == "AWAKE"


def test_without_radar_calibration_there_is_no_label():
    tr = sr.SleepTracker(EMPTY)
    assert tr.state(0, True, calibrated=False)["label"] is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
