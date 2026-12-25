"""Calibrate the mesh by itself, whenever the radar says the room is empty.

``mesh_calibrate.py`` needs a person to record an empty room. This does the
same job while the dashboard runs, in any room, with nothing to press:

1. **Is the room empty?** The radar's energy *wobbles* when a person is in view,
   even one standing still, and does not in an empty room. Wobble is the
   standard deviation over WOBBLE_S of the log energy, averaged over gates 2-8.
   It is a ratio, so it needs no calibration of its own. Measured on the nine
   2026-12-24 recordings: empty at most 0.17, walking or standing at least 0.30.
2. **Collect.** Link ranks and radar energy are kept only if the radar was quiet
   for GUARD_S before *and* after them. Calibrating on a walking person makes
   Wi-Fi blind to walking, so a doubtful moment is thrown away.
3. **Calibrate.** First after FIRST_S of empty room (state "provisional"), then
   again for every further REFRESH_S, using the latest FULL_S ("ready"). The
   maths is ``mesh_calibrate``'s own.
4. **Notice a moved board.** If the newest empty minute sits MOVED_SIGMA away from
   the calibration, that link's older samples are dropped and it starts over.

Limits: it sees only what the radar sees. Someone outside the radar's view is
"empty" to it, and a fan or pet may keep it from ever calibrating. WOBBLE_LIMIT
was set on one room and one radar position.
"""

from __future__ import annotations

import collections

import numpy as np

import mesh_calibrate as mc
from mesh_engine import RADAR_PCTL, RADAR_WIN_MIN, RADAR_WIN_S, STEP_S, radar_score

WOBBLE_S = 10.0
WOBBLE_GATES = slice(2, 9)      # 1.4 to 6.3 m; gates 0-1 are the radar's own near field
WOBBLE_FLOOR = 20.0             # raw energy of a silent gate: keeps the log from amplifying noise
WOBBLE_LIMIT = 0.24
WOBBLE_MIN_REPORTS = 70         # of ~95 in WOBBLE_S; fewer cannot vouch for an empty room
GUARD_S = 15.0
FIRST_S = 120.0
FULL_S = 600.0
REFRESH_S = 60.0
MOVED_SIGMA = 3.0


class AutoCalibrator:
    """Fed by MeshEngine; ``step`` returns a new profile whenever there is one."""

    def __init__(self, step_s: float = STEP_S):
        self.step_s = step_s
        self.energy: collections.deque = collections.deque()    # (t, energy per gate)
        self.wobble: float | None = None
        self.quiet_since: float | None = None
        self.pending: collections.deque = collections.deque()   # (t, ranks, radar window)
        self.ranks: dict = {}          # (rx, tx, channel) -> recent empty-room ranks
        self.radar_windows: collections.deque = collections.deque(maxlen=int(FULL_S / (RADAR_WIN_S / 2)))
        self.last_radar_window = float("-inf")
        self.since_refresh = 0.0       # accepted seconds since the last calibration
        self.profile: dict | None = None
        self.moves = 0
        self.on_update = None          # optional callback(profile)

    # -- is the room empty? --------------------------------------------------

    def add_radar(self, t: float, energy) -> None:
        self.energy.append((t, energy))

    def _measure_wobble(self, now: float) -> float | None:
        while self.energy and self.energy[0][0] <= now - WOBBLE_S:
            self.energy.popleft()
        if len(self.energy) < WOBBLE_MIN_REPORTS:
            return None
        e = np.asarray([en for _, en in self.energy], float)[:, WOBBLE_GATES]
        return float(np.log(e + WOBBLE_FLOOR).std(axis=0).mean())

    @property
    def occupied(self) -> bool:
        return self.wobble is not None and self.wobble >= WOBBLE_LIMIT

    # -- collecting ----------------------------------------------------------

    def _radar_window(self, now: float):
        """Same statistic as mesh_calibrate.radar_windows, one per half window."""
        if now - self.last_radar_window < RADAR_WIN_S / 2:
            return None
        e = [en for t, en in self.energy if t >= now - RADAR_WIN_S]
        if len(e) < RADAR_WIN_MIN:
            return None
        self.last_radar_window = now
        return np.percentile(np.asarray(e, float), RADAR_PCTL, axis=0)

    def step(self, now: float, ranks: dict) -> dict | None:
        """``ranks``: {(rx, tx, channel): effective rank} of the links live now."""
        self.wobble = self._measure_wobble(now)
        if self.wobble is None or self.occupied:
            self.quiet_since = None
            self.pending.clear()
            return None
        if self.quiet_since is None:
            self.quiet_since = now
        if now - self.quiet_since >= GUARD_S:
            self.pending.append((now, ranks, self._radar_window(now)))
        while self.pending and self.pending[0][0] <= now - GUARD_S:
            _, accepted, window = self.pending.popleft()
            for key, rank in accepted.items():
                self.ranks.setdefault(key, collections.deque(maxlen=self._steps(FULL_S))).append(rank)
            if window is not None:
                self.radar_windows.append(window)
            self.since_refresh += self.step_s
        return self._refresh()

    def _steps(self, seconds: float) -> int:
        return int(round(seconds / self.step_s))

    # -- calibrating ---------------------------------------------------------

    def _refresh(self) -> dict | None:
        if self.since_refresh < REFRESH_S:
            return None
        if self.profile:
            self._drop_outdated()
        need = self._steps(REFRESH_S if self.profile else FIRST_S)
        usable = {k: list(r) for k, r in self.ranks.items() if len(r) >= need}
        radar = mc.radar_baseline(np.array(self.radar_windows)) if self.radar_windows else None
        if not usable or radar is None:
            return None
        self.since_refresh = 0.0
        profile = mc.build_from_ranks(usable, "automatic")
        profile["radar"] = radar
        profile["automatic"] = True
        self.profile = profile
        if self.on_update:
            self.on_update(profile)
        return profile

    def _drop_outdated(self) -> None:
        """Forget samples from before a board or the radar was moved.

        The last minute's median only shifts once most of that minute is from
        the new place, so its second half is certain to be: only that is kept.
        """
        n = self._steps(REFRESH_S)
        moved = False
        for (rx, tx, _), r in self.ranks.items():
            cal = self.profile["links"].get(f"{rx}|{tx}")
            recent = list(r)[-n:]
            if cal and len(r) > n and abs(np.median(recent) - cal["median"]) / cal["spread"] > MOVED_SIGMA:
                r.clear()
                r.extend(recent[n // 2:])
                moved = True
        n = int(REFRESH_S / (RADAR_WIN_S / 2))
        recent = list(self.radar_windows)[-n:]
        cal = self.profile["radar"]
        if len(self.radar_windows) > n and radar_score(np.median(recent, axis=0), cal) >= cal["threshold"]:
            self.radar_windows.clear()
            self.radar_windows.extend(recent[n // 2:])
            moved = True
        self.moves += moved

    # -- output --------------------------------------------------------------

    def snapshot(self) -> dict:
        collected = min((len(r) for r in self.ranks.values()), default=0) * self.step_s
        state = "learning" if not self.profile else "provisional" if collected < FULL_S else "ready"
        return {"state": state, "collected_s": round(collected, 1), "first_s": FIRST_S, "full_s": FULL_S,
                "room": "unknown" if self.wobble is None else "occupied" if self.occupied else "empty",
                "wobble": None if self.wobble is None else round(self.wobble, 3),
                "wobble_limit": WOBBLE_LIMIT, "moves": self.moves}
