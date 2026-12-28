"""Rest / sleep labels from radar movement, the way wrist actigraphy does it.

Sleep trackers in wearables mostly count body movements: long stretches with
almost none read as sleep. This does the same without a wearable, from the
S3KM1110's per-gate energy:

* each second, the change in energy above the empty room (summed over the
  zone's gates, relative to their total) is a movement second when > MOVE_CHANGE;
* a rolling 30 s epoch with >= MOVE_SECS movement seconds is "moving";
* still for ASLEEP_AFTER_S while present -> LIKELY ASLEEP, dated from the start
  of the stillness; a single turn-over does not wake it, repeated ones do.

Thresholds come from the 2026-12-04 takes (empty 0%, still sitting and phone
scrolling 0%, walking and talking 100% of epochs moving; exaggerated 10/min
deep breathing also reads as moving). They are provisional: no overnight
recording has been scored yet.

Limits, stated in the UI: this describes a ZONE (the bed's distance band from
the radar), not a person. Several people in the zone share one reading, and one
of them moving makes it read awake. Lying still awake (reading, phone) looks
like sleep, the same weakness wearables have.
"""
from __future__ import annotations

import collections

import numpy as np

GATE_M = 0.7            # S3KM1110 distance gate
MOVE_CHANGE = 0.15      # relative 1 s energy change that counts as a movement second
EPOCH_S = 30            # rolling epoch
MOVE_SECS = 5           # movement seconds in an epoch that make it "moving"
ASLEEP_AFTER_S = 20 * 60
WAKE_WINDOW_S = 120     # this many seconds of ...
WAKE_MOVING_S = 60      # ... moving epochs ends a sleep (getting up, awake)
RESTLESS_WINDOW_S = 15 * 60
RESTLESS_EVENTS = 3     # turn-overs in that window while asleep -> RESTLESS
MIN_READINGS_PER_S = 5
QUIET_MIN_SECONDS = 4   # seconds of change measured before "quiet" means anything


class SleepTracker:
    def __init__(self, empty_median, zone_m: tuple | None = None):
        self.empty = np.asarray(empty_median, float)
        self.set_zone(zone_m)

    def set_zone(self, zone_m: tuple | None) -> None:
        """zone_m = (from, to) metres from the radar, or None for every gate but 0
        (the radar's own near field)."""
        n = len(self.empty)
        if zone_m is None:
            self.gates = np.arange(1, n)
        else:
            lo, hi = zone_m
            g = [i for i in range(n) if (i + 1) * GATE_M > lo and i * GATE_M < hi]
            self.gates = np.array(g or [max(0, min(n - 1, int(lo / GATE_M)))])
        self.zone_m = zone_m
        self.reset()

    def reset(self) -> None:
        self.sec = None                 # current whole second
        self.acc: list = []             # readings in it
        self.prev = None                # last second's mean excess energy
        self.moves = collections.deque()      # (second, moved?) over the epoch
        self.moving_hist = collections.deque()  # (t, moving) over WAKE_WINDOW_S
        self.events = collections.deque()     # start times of moving periods
        self.moving = False
        self.still_since = None
        self.asleep_since = None
        self.present_since = None
        self.change = None

    # -- feeding -----------------------------------------------------------

    def add(self, t: float, energy) -> None:
        s = int(t)
        if self.sec is not None and s != self.sec:
            self._close_second(self.sec)
        if self.sec != s:
            self.sec, self.acc = s, []
        self.acc.append(np.asarray(energy, float))

    def _close_second(self, s: int) -> None:
        if len(self.acc) < MIN_READINGS_PER_S:
            self.prev = None
            return
        m = np.vstack(self.acc).mean(0)[self.gates]
        excess = np.clip(m - self.empty[self.gates], 0, None)
        if self.prev is not None:
            self.change = float(np.abs(excess - self.prev).sum() / (excess.sum() + self.empty[self.gates].sum()))
            self.moves.append((s, self.change > MOVE_CHANGE))
        self.prev = excess
        while self.moves and self.moves[0][0] <= s - EPOCH_S:
            self.moves.popleft()

    def quiet_s(self, now: float) -> float | None:
        """Seconds since the last movement second in the zone; None until a few
        seconds of change have been measured."""
        if len(self.moves) < QUIET_MIN_SECONDS:
            return None
        last = max((sec for sec, m in self.moves if m), default=None)
        if last is None:
            return float(now - self.moves[0][0])
        return float(now - (last + 1))

    # -- decision ----------------------------------------------------------

    def step(self, now: float, present: bool) -> None:
        if not present:
            self.present_since = self.still_since = self.asleep_since = None
            self.moving = False
            return
        if self.present_since is None:
            self.present_since = self.still_since = now
        moving = sum(m for _, m in self.moves) >= MOVE_SECS
        if moving and not self.moving:
            self.events.append(now)
        self.moving = moving
        self.moving_hist.append((now, moving))
        while self.moving_hist and self.moving_hist[0][0] < now - WAKE_WINDOW_S:
            self.moving_hist.popleft()
        while self.events and self.events[0] < now - RESTLESS_WINDOW_S:
            self.events.popleft()

        if moving:
            if self.asleep_since is not None:
                step = (self.moving_hist[-1][0] - self.moving_hist[-2][0]) if len(self.moving_hist) > 1 else 0.5
                moving_s = sum(1 for _, m in self.moving_hist if m) * step
                if moving_s >= WAKE_MOVING_S:
                    self.asleep_since = None        # up, or properly awake
            if self.asleep_since is None:
                self.still_since = None
        else:
            if self.still_since is None:
                self.still_since = now
            if self.asleep_since is None and now - self.still_since >= ASLEEP_AFTER_S:
                self.asleep_since = self.still_since   # onset = start of the stillness

    def state(self, now: float, present: bool, calibrated: bool = True) -> dict:
        recent = sum(1 for e in self.events if e >= now - 600)
        if not calibrated:
            label = None
        elif not present:
            label = "AWAY"
        elif self.asleep_since is not None:
            restless = sum(1 for e in self.events if e >= self.asleep_since) >= RESTLESS_EVENTS
            label = "RESTLESS" if restless else "LIKELY ASLEEP"
        elif self.moving:
            label = "AWAKE"
        else:
            label = "RESTING"
        still = (now - self.still_since) if (present and self.still_since is not None and not self.moving) else 0.0
        return {
            "label": label,
            "still_s": round(still, 1),
            "asleep_s": round(now - self.asleep_since, 1) if self.asleep_since is not None else None,
            "asleep_after_s": ASLEEP_AFTER_S,
            "movements_10min": recent,
            "moving": self.moving,
            "change": None if self.change is None else round(self.change, 3),
            "zone_m": list(self.zone_m) if self.zone_m else None,
            "note": "describes the zone, not a person: several people in it share one reading",
        }
