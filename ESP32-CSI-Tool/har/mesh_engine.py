"""Live state for the ESP-NOW mesh: nodes, directed links, radar, activity.

Fed one serial line at a time (from any number of boards), stepped on a fixed
interval, and read as a JSON-ready snapshot by ``dashboard/mesh_server.py``.

What each link measures
-----------------------
Every directed link (receiver <- transmitter) takes its last ``N_FRAMES`` of
CSI amplitude (a fixed count, not a fixed time: see N_FRAMES), drops null and pilot bins, applies the Hampel filter (the
counting path, not the low-pass activity chain -- see CONTEXT.md section 13),
and computes ``effective_rank``. Then, per link:

* **Calibrated** (``har/rooms/mesh/profile.json`` from ``mesh_calibrate.py``):
  active while ``|rank - empty median| / empty spread`` is past the link's
  threshold. A level, so continuous walking reads as continuous activity, and
  no warm-up is needed. Direction-free on purpose: people push the mesh link's
  rank *down* (empty 34.2, occupied 7.4) where the room1 router link went *up*.
* **Uncalibrated**: the 6 s vs 45 s contrast of ``presence_events`` on the
  raw rank, now in either direction (|z|). It catches the *start* of motion
  only -- steady motion becomes its own baseline -- and needs the 45 s warm-up.

The radar adds motion of its own: a target whose distance keeps changing.

What it cannot do, stated in the UI as well
-------------------------------------------
* CSI here detects **motion**. A still person is near-invisible to it
  (DATA.md section 7). The radar covers that case; without radar a still
  occupant reads as empty once the 45 s timeout passes.
* Which link fired is a coarse hint at *where*, not a position estimate.
* A calibration ages: room1's empty baseline drifted +0.578 in 70 min. The
  snapshot carries the calibration's age so the page can say when it is stale.
"""

from __future__ import annotations

import collections
import dataclasses
import re
import time

import numpy as np

import count_features as cf
import csi_pipeline as cp
import mmwave
import presence_events as pev
import sleep_rule

STEP_S = 0.5           # detector cadence; the validated defaults assumed 0.5 s
WINDOW_S = 4.0         # rank window, as in the counting path
MIN_FRAMES = 40        # kept for the page's "too few frames" (10/s x 4 s)
# Every reading uses exactly N_FRAMES frames, however long they took to arrive.
# effective_rank falls with the number of frames even in an empty room
# (measured 2026-12-01, empty recording thinned: 36/s -> 33.8, 20/s -> 29.3,
# 15/s -> 26.1), so a time window turned lost packets -- people sitting in the
# line of sight -- into fake "motion". With a fixed count the empty room read
# 25.5 / 25.4 / 25.4 at 36 / 25 / 15 frames/s.
N_FRAMES = 64
MAX_SPAN_S = 6.0       # ...collected within this long, i.e. at least ~11 frames/s
STALE_S = 3.0          # a node or link silent this long is shown offline
USB_STALE_S = 7.0      # boards announce themselves every 5 s (MESH_NODE)
RADAR_STALE_S = 2.0    # the radar reports every 100 ms
STILL_ON_LINK_S = 4.0  # radar energy quiet this long + a disturbed link = a still person on it
MOVING_HOLD_S = 3.0    # "moving" for this long after the last motion event
RATE_SPAN_S = 3.0
HOLD_S = pev.TIMEOUT_S # "recent motion" for this long after the last activity
STALE_CAL_MIN = 30.0   # DATA.md 5.3: a calibration is degraded after ~30 min

# Radar motion: a present target whose distance spreads by this much (raw
# units, cm per the datasheet) over RADAR_MOVE_S. PROVISIONAL: picked from one
# unlabelled session (3 s std median 3.2, p90 9.7 with two people moving);
# set it from the labelled walking/sitting recordings before quoting it.
RADAR_MOVE_S = 3.0
RADAR_MOVE_STD = 6.0
# ...and the distance must change this many times in that window. With two
# people the radar reports one target and switches between them: one jump
# (325 -> 105 in the 2026-12-01 sitting recording) is a switch, not motion.
RADAR_MIN_CHANGES = 4
# The radar's module loses a target's distance easily; its energy does not. A
# walking person's echo swells and fades by gate, a standing one's stays level:
# the "swing" is the standard deviation of the log energy over RADAR_SWING_S
# one-second means, for the gate where it is largest. 2026-12-24 recordings:
# limits from 0.40 to 0.50 gave walking 90-99%, standing 0-4%, empty 0%.
RADAR_SWING_S = 6
RADAR_SWING_MIN = 0.45
RADAR_SWING_GATES = slice(1, 9)
RADAR_SWING_FLOOR = 20.0       # raw energy of a silent gate
RADAR_SWING_REPORTS = 4        # needed in each second
# Close to the radar a standing person's echo swings as much as a walker's
# (2026-12-25, 0.5 m: median 0.71, over the limit 79% of the time). But the
# module holds one distance for anyone who stays in place, so a swing counts
# only while the distance has changed. The other way round, a walker far from
# the radar hardly swings (3.9 m: median 0.25) but does change distance: that
# many different distances, this far apart, is motion without a swing.
RADAR_PLACE_S = 6.0
RADAR_PLACES = 3
RADAR_PLACES_SPREAD = 20       # raw units, cm per the datasheet
# A walking person makes the received power fluctuate. Standard deviation of
# RSSI over the N_FRAMES window, in dB: needs no calibration, and unlike a low
# rank it does not fire on someone standing in the path. Same recordings:
# walking 92% / 62%, standing 0%, empty 0%, on Wi-Fi alone.
RSSI_SWING_DB = 1.2
# Seated people barely move, and the radar lost both of them for 9 s in the
# sitting recording, which read EMPTY. Hold "present" this long after the last
# sighting -- the same idea as the motion timeout.
RADAR_KEEP_S = 15.0
# Calibrated radar presence. The module's own present flag dropped a seated
# person for a whole minute (2026-12-04, take 01-24-53: 0 of 567 reports) while
# that person's gate energy stayed ~2.5x the empty room's. With a radar
# baseline in the profile (mesh_calibrate.py), presence is instead: the
# RADAR_PCTL-th percentile of energy over RADAR_WIN_S, per gate, robust-z
# against the empty room, max over gates, past the calibrated threshold.
# A still person's micro-motion comes in bursts; a 2 s median smoothed them
# away for someone seated ~1 m from the radar (take 01-44-52: 40% of windows).
# Swept 2/4/6 s x median/mean/p90 on all 2026-12-04 takes: 6 s p90 gave held-out
# empty 0% (4 takes), seated 100% / 100% / 93%, walking 100%.
RADAR_WIN_S = 6.0
RADAR_PCTL = 90
RADAR_WIN_MIN = 30     # reports needed in the window (~9.5/s)
# ...for this many consecutive steps: one window touching the threshold in an
# empty room (01-10-17 at 53.5 s, score 8.0 vs 8.0, 2 s median) otherwise
# became 15 s of presence through RADAR_KEEP_S.
RADAR_RUN = 3
# A link is active only after this many consecutive windows past its
# threshold: one window at 6.2 against 5.9 while seated read as MOVING.
ACTIVE_RUN = 2


@dataclasses.dataclass
class Link:
    rx: str
    tx: str
    detector: pev.EventDetector
    frames: collections.deque = dataclasses.field(default_factory=collections.deque)
    rssi: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=200))
    layout: object = None
    layout_error: str | None = None
    last_t: float = 0.0
    rank: float | None = None
    z: float = 0.0
    event: bool = False            # active this step (calibrated level, or |z| event)
    cal: dict | None = None        # this link's empty-room calibration, if any
    level: float | None = None     # |rank - empty median| / empty spread
    since_active: float = float("inf")
    over_run: int = 0              # consecutive windows past the threshold
    channel: int | None = None     # Wi-Fi channel the frames arrived on
    rssi_std: float = 0.0          # dB, over the last N_FRAMES

    @property
    def score(self) -> float:
        """One number on the event detector's scale: 3.0 is the threshold."""
        power = self.rssi_std / RSSI_SWING_DB * pev.ENTER_Z
        if self.cal and self.level is not None:
            return max(self.level / self.cal["threshold"] * pev.ENTER_Z, power)
        return max(abs(self.z), power)

    def ready(self) -> bool:
        return self.cal is not None or len(self.detector.long) >= self.detector.n_long


def radar_score(energy, cal: dict) -> float:
    """Strongest gate's robust deviation above the empty room's energy."""
    med = np.asarray(cal["median"], float)
    mad = np.asarray(cal["mad"], float)
    e = np.asarray(energy, float)[: len(med)]
    return float(np.max((e - med) / mad))


# A mesh MAC, exactly: 1A:xx:xx:xx:xx:xx. Serial corruption can splice two
# rows so that a valid CSI payload follows a garbage receiver field; on
# 2026-12-04 one such row created a fourth "node" whose MAC was a run of CSI
# numbers, renumbering every real board on the map.
MESH_MAC_RE = re.compile(r"^1A(:[0-9A-Fa-f]{2}){5}$")


class MeshEngine:
    def __init__(self, expected_nodes: int = 3, mode: str = "live",
                 step_s: float = STEP_S, window_s: float = WINDOW_S,
                 profile: dict | None = None, auto=None):
        # A calibration is only valid for the reading it was made with: one
        # from 4 s time windows would compare different quantities.
        if profile and profile.get("frames") != N_FRAMES:
            print(f"warning: calibration made with frames={profile.get('frames')}, engine uses "
                  f"{N_FRAMES}; ignoring it -- re-run mesh_calibrate.py", flush=True)
            profile = None
        self.profile = profile
        self.auto = auto                   # optional auto_calibrate.AutoCalibrator
        self.cal_mismatch: str | None = None
        self.radar_track: collections.deque = collections.deque()   # (t, present, distance)
        self.radar_since_motion = float("inf")
        self.swing_run = 0                      # consecutive steps with the radar echo swinging
        self.since_swing = float("inf")
        self.radar_last_seen = float("-inf")    # last report with a target
        self.radar_local_t = float("-inf")      # last report printed by the radar node itself
        self.radar_energy: collections.deque = collections.deque()  # (t, energy per gate)
        self.radar_cal: dict | None = (profile or {}).get("radar")
        # "radar_off": true in the profile ignores the radar entirely (Wi-Fi only),
        # e.g. with the radar behind a door, where its empty-room echoes vary too
        # little to calibrate (through-door null check: 93% false presence).
        self.radar_off = bool((profile or {}).get("radar_off"))
        # rest / sleep labels for a zone of the room (sleep_rule.py); needs the
        # radar's empty-room baseline
        self.sleep = sleep_rule.SleepTracker(self.radar_cal["median"]) if self.radar_cal else None
        self.sleep_zone_m: tuple | None = None  # kept for a tracker created later (set_profile)
        self.radar_score: float | None = None   # calibrated presence score, if calibrated
        self.radar_run = 0                      # consecutive steps past the radar threshold
        self.radar_last_distance = 0            # last distance the module reported with a target
        self.expected_nodes = expected_nodes
        self.mode = mode
        self.step_s = step_s
        self.window_s = window_s
        self.links: dict = {}
        self.nodes: dict = {}              # mac -> {"port", "last_rx", "last_tx"}
        self.port_node: dict = {}          # port -> receiver mac
        self.radar: dict | None = None     # latest decoded reading + where from
        self.activity = {"state": "NO SIGNAL", "source": "-", "detail": "", "since": None, "zones": []}
        self.events: collections.deque = collections.deque(maxlen=8)
        self.started = None
        self.rejected = 0

    def set_profile(self, profile: dict) -> None:
        """Swap in a new calibration while running (automatic calibration)."""
        self.profile = profile
        self.radar_cal = profile["radar"]
        if self.sleep is None:
            self.sleep = sleep_rule.SleepTracker(self.radar_cal["median"], self.sleep_zone_m)
        else:
            self.sleep.empty = np.asarray(self.radar_cal["median"], float)
        for (rx, tx), link in self.links.items():
            cal = profile["links"].get(f"{rx}|{tx}")
            link.cal = cal if cal and cal["channel"] == link.channel else None

    # -- input -------------------------------------------------------------

    def _node(self, mac: str) -> dict:
        return self.nodes.setdefault(mac, {"port": None, "last_rx": 0.0, "last_tx": 0.0, "last_usb": 0.0})

    def _usb(self, mac: str, port: str, now: float) -> None:
        """Any line on this port shows that node is plugged into this machine."""
        node = self._node(mac)
        node["port"], node["last_usb"] = port, now

    def feed_line(self, line: str, port: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if self.started is None:
            self.started = now
        if line.startswith("CSI_DATA,"):
            parts = line.split(",", 3)
            frame = cp.parse_line(line)
            if frame is None or len(parts) < 4:
                self.rejected += 1
                return
            rx, tx = parts[1], parts[2]
            if not MESH_MAC_RE.match(tx):
                if tx.startswith("1A:"):
                    self.rejected += 1      # a mesh row with a corrupt MAC
                return  # only mesh transmitters; firmware filters these too
            if not MESH_MAC_RE.match(rx):
                self.rejected += 1
                return
            self.port_node[port] = rx
            self._usb(rx, port, now)
            self._node(rx)["last_rx"] = now
            self._node(tx)["last_tx"] = now
            link = self.links.get((rx, tx))
            if link is None:
                link = Link(rx, tx, pev.EventDetector(self.step_s, confirm_level=None))
                if self.profile:
                    cal = self.profile.get("links", {}).get(f"{rx}|{tx}")
                    # A calibration belongs to one channel: the empty room's
                    # CSI on channel 6 says nothing about channel 13.
                    if cal and cal.get("channel") == frame.channel:
                        link.cal = cal
                    elif cal:
                        self.cal_mismatch = (f"calibration is for channel {cal.get('channel')}, "
                                             f"link runs on {frame.channel}")
                self.links[(rx, tx)] = link
            link.channel = frame.channel
            link.frames.append((now, frame.amplitude))
            link.rssi.append(frame.rssi)
            link.last_t = now
            horizon = now - max(MAX_SPAN_S, RATE_SPAN_S) - 1.0
            while link.frames and link.frames[0][0] < horizon:
                link.frames.popleft()
        elif line.startswith("MMWAVE,") and not self.radar_off:
            reading = mmwave.parse_line(line)
            if reading is not None:
                # Relayed lines name the radar node; local ones come from the
                # node on this port. If that is not known yet (no banner seen),
                # keep the last known owner rather than flicker to "unknown".
                local = self.port_node.get(port)
                if local and reading.source is None:
                    self._usb(local, port, now)
                node = reading.source or local or (self.radar["node"] if self.radar else None)
                if node:
                    self._node(node)
                self.radar = {"reading": reading, "t": now, "port": port, "node": node}
                if reading.present and self.radar_cal is None:
                    self.radar_last_seen = now
                if reading.present and reading.distance > 0:
                    self.radar_last_distance = reading.distance
                # Each report can arrive twice: printed by the radar node and
                # relayed by a peer. Track one path only, or every distance
                # change is counted twice and interleaved copies look like jumps.
                if reading.source is None:
                    self.radar_local_t = now
                if reading.source is None or now - self.radar_local_t > 1.0:
                    self.radar_track.append((now, reading.present, reading.distance))
                    self.radar_energy.append((now, reading.energy))
                    if self.sleep is not None:
                        self.sleep.add(now, reading.energy)
                    if self.auto is not None:
                        self.auto.add_radar(now, reading.energy)
                while self.radar_energy and self.radar_energy[0][0] < now - RADAR_WIN_S:
                    self.radar_energy.popleft()
                while self.radar_track and self.radar_track[0][0] < now - max(RADAR_MOVE_S, RADAR_PLACE_S):
                    self.radar_track.popleft()
        elif line.startswith("MESH_NODE,"):
            mac = line.split(",")[1].strip()
            if MESH_MAC_RE.match(mac):
                self.port_node[port] = mac
                self._usb(mac, port, now)

    # -- processing --------------------------------------------------------

    def _update_link(self, link: Link, now: float) -> None:
        if now - link.last_t > STALE_S:
            link.event = False
            link.since_active += self.step_s
            return
        # Exactly N_FRAMES: see N_FRAMES. This also covers a link's first
        # seconds, whose half-filled time windows once read up to 25 sigma.
        window = [a for t, a in link.frames if t >= now - MAX_SPAN_S]
        if len(window) < N_FRAMES:
            link.event = False
            link.over_run = 0
            link.since_active += self.step_s
            return
        recent = window[-N_FRAMES:]
        amp = np.vstack(recent)
        if link.layout is None:
            try:
                link.layout = cp.detect_layout(amp)
            except cp.LayoutError as exc:
                link.layout_error = str(exc)
                return
        data = cp.hampel_filter(cp.remove_null_pilot(amp, link.layout))[0]
        link.rank = float(cf.effective_rank(data))
        _, link.z, _ = link.detector.update(link.rank, self.step_s)
        if link.cal:
            link.level = abs(link.rank - link.cal["median"]) / link.cal["spread"]
            over = link.level >= link.cal["threshold"]
        else:
            # either direction: the sign of the change differs between links
            over = link.ready() and abs(link.z) >= link.detector.enter_z
        link.rssi_std = float(np.std(list(link.rssi)[-N_FRAMES:]))
        over = over or link.rssi_std >= RSSI_SWING_DB
        link.over_run = link.over_run + 1 if over else 0
        link.event = link.over_run >= ACTIVE_RUN
        link.since_active = 0.0 if link.event else link.since_active + self.step_s

    def _radar_fresh(self, now: float) -> dict | None:
        if self.radar and now - self.radar["t"] <= RADAR_STALE_S:
            return self.radar
        return None

    def radar_swing(self, now: float) -> float | None:
        """How much the strongest-varying gate's echo swells and fades. See RADAR_SWING_S."""
        if not self._radar_fresh(now):
            return None
        means = []
        for i in range(RADAR_SWING_S):
            e = [en for t, en in self.radar_energy if now - i - 1 < t <= now - i]
            if len(e) < RADAR_SWING_REPORTS:
                return None
            means.append(np.log(np.asarray(e, float)[:, RADAR_SWING_GATES] + RADAR_SWING_FLOOR).mean(axis=0))
        return float(np.std(means, axis=0).max())

    def radar_places(self, now: float) -> set:
        """The different distances the module gave a target in the last RADAR_PLACE_S."""
        return {dist for t, present, dist in self.radar_track if present and t >= now - RADAR_PLACE_S}

    def radar_motion(self, now: float) -> tuple:
        """(moving, distance std) from the last RADAR_MOVE_S of readings."""
        d = [dist for t, present, dist in self.radar_track if present and t >= now - RADAR_MOVE_S]
        if len(d) < 10 or not self._radar_fresh(now):
            return False, None
        std = float(np.std(d))
        changes = sum(1 for a, b in zip(d, d[1:]) if a != b)
        return std >= RADAR_MOVE_STD and changes >= RADAR_MIN_CHANGES, std

    def radar_calibrated_score(self, now: float) -> float | None:
        """Max per-gate robust z of the last RADAR_WIN_S of energy vs the empty room."""
        cal = self.radar_cal
        e = [en for t, en in self.radar_energy if t >= now - RADAR_WIN_S]
        if cal is None or len(e) < RADAR_WIN_MIN or not self._radar_fresh(now):
            return None
        return radar_score(np.percentile(np.asarray(e, float), RADAR_PCTL, axis=0), cal)

    def radar_present(self, now: float) -> bool:
        """Present now, or within RADAR_KEEP_S of the last sighting."""
        return bool(self._radar_fresh(now)) and now - self.radar_last_seen <= RADAR_KEEP_S

    def set_sleep_zone(self, zone_m: tuple | None) -> None:
        self.sleep_zone_m = zone_m
        if self.sleep is not None:
            self.sleep.set_zone(zone_m)

    def zone_present(self, now: float, radar_present: bool) -> bool:
        """Someone in the sleep zone. With a zone set, decided from the energy in
        the zone's own gates against the empty room (same test as room presence,
        restricted to those gates). Not from the module's single reported
        distance: that follows the strongest target, so a person walking
        elsewhere made a still sleeper in the zone vanish (live test 2026-12-04)."""
        if not radar_present or self.sleep is None:
            return False
        if self.sleep.zone_m is None:
            return True
        cal = self.radar_cal
        e = [en for t, en in self.radar_energy if t >= now - RADAR_WIN_S]
        if len(e) < RADAR_WIN_MIN:
            return False
        p = np.percentile(np.asarray(e, float), RADAR_PCTL, axis=0)
        g = self.sleep.gates
        z = (p[g] - np.asarray(cal["median"], float)[g]) / np.asarray(cal["mad"], float)[g]
        return bool(np.max(z) >= cal["threshold"])

    def step(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for link in self.links.values():
            self._update_link(link, now)
        if self.auto is not None:
            profile = self.auto.step(now, {(l.rx, l.tx, l.channel): l.rank for l in self.links.values()
                                           if l.rank is not None and l.last_t >= now - 1.0})
            if profile:
                self.set_profile(profile)

        live = [l for l in self.links.values() if now - l.last_t <= STALE_S]
        warm = [l for l in live if l.ready()]
        radar = self._radar_fresh(now)
        self.radar_score = self.radar_calibrated_score(now)
        above = self.radar_score is not None and self.radar_score >= self.radar_cal["threshold"]
        self.radar_run = self.radar_run + 1 if above else 0
        if self.radar_run >= RADAR_RUN:
            self.radar_last_seen = now
        # Still learning: the module's own flag misses still people, wobble does not.
        learning = self.auto is not None and self.radar_cal is None
        if learning and self.auto.occupied:
            self.radar_last_seen = now
        radar_present = self.radar_present(now)
        swing = self.radar_swing(now) if radar_present else None
        places = self.radar_places(now)
        # no distance at all: the module has lost the target, so the swing decides alone
        swings = swing is not None and swing >= RADAR_SWING_MIN and len(places) != 1
        travels = radar_present and len(places) >= RADAR_PLACES and max(places) - min(places) >= RADAR_PLACES_SPREAD
        self.swing_run = self.swing_run + 1 if swings or travels else 0
        self.since_swing = 0.0 if self.swing_run >= ACTIVE_RUN else self.since_swing + self.step_s
        # held like a link's motion: a turn at the end of a lap is not standing still
        radar_moving = self.radar_motion(now)[0] or (radar_present and self.since_swing <= MOVING_HOLD_S)
        if self.sleep is not None:
            self.sleep.step(now, self.zone_present(now, radar_present))
        moving = [l for l in warm if l.since_active <= MOVING_HOLD_S]
        # The 45 s "recent motion" hold stands in for a sensor that sees still
        # people. A calibrated radar is that sensor (seated: 100% / 96%), so
        # when it is reporting and sees nobody, the hold ends: one CSI spike in
        # an empty room (00-52-02) otherwise read as 45 s of occupancy.
        radar_clears = self.radar_score is not None and not radar_present
        held = [l for l in warm if l.since_active <= HOLD_S]
        self.radar_since_motion = 0.0 if radar_moving else self.radar_since_motion + self.step_s

        # Motion is located by link, i.e. by the pair of nodes it runs
        # between. That is a zone, not a position, and never a head count.
        zones = sorted({self.zone(l) for l in moving})

        # A person sitting still ON a link keeps it above its empty-room level,
        # which alone reads as motion (seated on the ESP-02/ESP-03 line: MOVING
        # 100% of three 2026-12-04 takes). When the radar sees them and its
        # energy has not changed for STILL_ON_LINK_S, that link marks where a
        # still person is: 76-94% of those takes, 0-4% of walking takes.
        quiet = self.sleep.quiet_s(now) if (self.sleep is not None and self.sleep.zone_m is None) else None
        still_on_link = (moving and not radar_moving and radar_present
                         and quiet is not None and quiet >= STILL_ON_LINK_S)
        if still_on_link:
            top = max(moving, key=lambda l: l.score)
            state, source = "STILL PRESENCE", "CSI+RADAR"
            detail = f"someone still near {self.zone(top)}"
        elif moving or radar_moving:
            state = "MOVING"
            source = ("CSI+RADAR" if moving and radar_present else "CSI" if moving else "RADAR")
            if moving:
                top = max(moving, key=lambda l: l.score)
                detail = f"motion between {self.zone(top)}"
            else:
                detail = (f"radar target moving at ~{radar['reading'].distance / 100:.1f} m; "
                          "no link disturbed")
        elif radar_present:
            state, source = "STILL PRESENCE", "RADAR"
            lost = now - self.radar_last_seen
            seen = now - self.radar_last_seen < 1.0
            detail = ("radar target, no motion on any link" if seen else
                      f"radar lost the target {lost:.0f} s ago; holding presence for "
                      f"{RADAR_KEEP_S:.0f} s (still people fade in and out)")
        elif held and not radar_clears:
            last = min(l.since_active for l in held)
            state, source = "RECENT MOTION", "CSI"
            detail = f"last motion {last:.0f} s ago, clears at {HOLD_S:.0f} s"
        elif live and not warm:
            # Without a baseline, "empty" would be a guess. The radar branch
            # above still reports a still occupant during warm-up.
            state, source, detail = "WARMING UP", "CSI", "building the 45 s baseline"
        elif radar and (self.auto.wobble is None if learning else
                        self.radar_cal is not None and self.radar_score is None):
            # A calibrated radar needs RADAR_WIN_MIN reports before it has an
            # opinion; until then "empty" would be a claim nothing has checked
            # (read EMPTY for ~2 s after a restart with 4 people in the room).
            state, source, detail = "WARMING UP", "RADAR", "filling the radar window"
        elif radar and self.radar_cal is not None and 0 < self.radar_run < RADAR_RUN:
            # the radar is past its threshold but not yet confirmed: keep the
            # current verdict rather than call the room empty for that second
            # (read WARMING UP -> EMPTY -> STILL PRESENCE with a person seated)
            state, source, detail = (self.activity["state"], self.activity["source"],
                                     self.activity["detail"])
        elif radar:
            # Only the radar can vouch for "empty": CSI cannot see a still
            # person, so "no motion" alone says nothing about occupancy.
            state, source = "EMPTY", "CSI+RADAR" if live else "RADAR"
            detail = "no motion, radar sees no target"
        elif live:
            state, source = "NO MOTION", "CSI"
            detail = ("occupancy unknown: CSI cannot see still people, and "
                      + ("the radar has gone silent" if self.radar else "no radar reaches this laptop"))
        else:
            state, source, detail = "NO SIGNAL", "-", "no mesh rows or radar"

        if state != self.activity["state"]:
            self.events.appendleft({"t": now, "state": state, "source": source})
            self.activity["since"] = now
        self.activity.update(state=state, source=source, detail=detail, zones=zones)

    def zone(self, link: Link) -> str:
        a, b = sorted((self.label(link.rx), self.label(link.tx)))
        return f"{a} <-> {b}"

    # -- output ------------------------------------------------------------

    def ordered_nodes(self) -> list:
        # The radar board is always ESP-01, the rest follow by MAC.
        radar = self.radar["node"] if self.radar else None
        return sorted(self.nodes, key=lambda mac: (mac != radar, mac))

    def label(self, mac: str) -> str:
        order = self.ordered_nodes()
        return f"ESP-{order.index(mac) + 1:02d}" if mac in order else mac

    def snapshot(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        radar = self._radar_fresh(now)
        radar_node = self.radar["node"] if self.radar else None

        nodes = []
        for i, mac in enumerate(self.ordered_nodes()):
            info = self.nodes[mac]
            receiving = now - info["last_rx"] <= STALE_S       # its CSI rows reach us
            usb = receiving or now - info["last_usb"] <= USB_STALE_S
            heard = now - info["last_tx"] <= STALE_S           # a peer hears it
            status = ("live" if usb and heard else "rx-only" if usb
                      else "tx-only" if heard else "offline")
            nodes.append({"id": f"ESP-{i + 1:02d}", "mac": mac, "index": i,
                          "port": info["port"], "status": status,
                          # plugged in and transmitting, but hears no peer: one
                          # direction of its link is down
                          "receiving": receiving,
                          "radar": mac == radar_node})

        links = []
        for (rx, tx), l in sorted(self.links.items()):
            span = [t for t, _ in l.frames if t >= now - RATE_SPAN_S]
            live = now - l.last_t <= STALE_S
            links.append({
                "rx": rx, "tx": tx, "rx_id": self.label(rx), "tx_id": self.label(tx),
                "live": live,
                "rate": round(len(span) / RATE_SPAN_S, 1) if live else 0.0,
                "rssi": round(float(np.mean(l.rssi)), 1) if l.rssi else None,
                "rank": None if l.rank is None else round(l.rank, 3),
                "z": round(l.z, 2),
                "calibrated": l.cal is not None,
                "level": None if l.level is None else round(l.level, 2),
                "threshold": l.cal["threshold"] if l.cal else l.detector.enter_z,
                # one scale for the page: 3.0 = this link's activity threshold
                "score": round(l.score, 2),
                # 0 at baseline, 0.5 at the threshold, 1 at twice it
                "disturbance": round(min(l.score / pev.ENTER_Z, 2.0) / 2.0, 3) if live else 0.0,
                "event": bool(l.event) and live,
                # a calibrated link needs no 45 s warm-up
                "warm": 1.0 if l.cal else round(min(len(l.detector.long) / l.detector.n_long, 1.0), 3),
                "since_motion_s": (None if l.since_active == float("inf")
                                   else round(l.since_active, 1)),
                "layout_error": l.layout_error,
            })

        radar_out = None
        if radar:
            r = radar["reading"]
            moving, spread = self.radar_motion(now)
            swing = self.radar_swing(now)
            moving = moving or (self.radar_present(now) and self.since_swing <= MOVING_HOLD_S)
            # With a calibration, "present" is the engine's decision, not the
            # module's flag: the flag dropped a seated person for a whole
            # minute (01-24-53) while the calibrated energy still saw them.
            # The distance is then the last one the module gave with a target.
            present = self.radar_present(now) if self.radar_cal or self.auto else r.present
            distance = r.distance if r.present else (self.radar_last_distance if present else 0)
            radar_out = {"node": radar_node, "node_id": self.label(radar_node) if radar_node else None,
                         "present": present, "module_present": r.present, "distance_raw": distance,
                         "calibrated": self.radar_cal is not None,
                         "score": None if self.radar_score is None else round(self.radar_score, 1),
                         "score_threshold": self.radar_cal["threshold"] if self.radar_cal else None,
                         "moving": moving,
                         "distance_std": None if spread is None else round(spread, 2),
                         "move_threshold": RADAR_MOVE_STD,
                         "swing": None if swing is None else round(swing, 3),
                         "energy": list(r.energy), "age_s": round(now - radar["t"], 2)}

        calibration = None
        if self.profile:
            age = None
            try:
                import datetime as _dt
                age = (now - _dt.datetime.fromisoformat(self.profile["created"]).timestamp()) / 60
            except (KeyError, ValueError):
                pass
            calibration = {
                "created": self.profile.get("created"),
                "recording": self.profile.get("recording"),
                "age_min": None if age is None else round(age, 1),
                "stale": age is not None and age > STALE_CAL_MIN,
                "links": len(self.profile.get("links", {})),
                "applied": sum(1 for l in self.links.values() if l.cal),
                "mismatch": self.cal_mismatch,
            }
        channels = collections.Counter(l.channel for l in self.links.values()
                                       if l.channel is not None and now - l.last_t <= STALE_S)

        since = self.activity["since"]
        return {
            "mode": self.mode,
            "t": now,
            "uptime_s": round(now - self.started, 1) if self.started else 0.0,
            "expected_nodes": self.expected_nodes,
            "nodes": nodes,
            "links": links,
            "radar": radar_out,
            # "never": no radar line has arrived this session; "lost": it was
            # reporting and went quiet (board reset, relay out of range)
            "radar_status": "live" if radar else ("lost" if self.radar else "never"),
            "sleep": (self.sleep.state(now, self.zone_present(now, self.radar_present(now)))
                      if self.sleep is not None else None),
            "calibration": calibration,
            "auto_calibration": self.auto.snapshot() if self.auto is not None else None,
            "channel": channels.most_common(1)[0][0] if channels else None,
            "activity": {**{k: v for k, v in self.activity.items() if k != "since"},
                         "for_s": round(now - since, 1) if since else 0.0,
                         # Deliberately never a number. One SISO link measures how
                         # much motion there is, not how many bodies (two people
                         # standing still read 0.46, one sitting 0.94: DATA.md 3),
                         # and this radar reports a single target.
                         "people": None,
                         "people_note": "presence only, not a head count"},
            "events": [{"ago_s": round(now - e["t"], 1), "state": e["state"],
                        "source": e["source"]} for e in self.events],
            "rejected_rows": self.rejected,
        }
