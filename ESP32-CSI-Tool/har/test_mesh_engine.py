"""Mesh engine + dashboard server, driven by the simulator's scripted scenario.

The simulator is crude on purpose; these tests check the plumbing and the
decision logic, not detection performance.
"""

import sys
import pathlib

import mesh_sim
from mesh_engine import MeshEngine

sys.path.insert(0, str(pathlib.Path(__file__).parent / "dashboard"))


def run(seconds, script=None, engine=None, sim=None):
    sim = sim or mesh_sim.MeshSim(script=script)
    eng = engine or MeshEngine(mode="demo")
    states = {}
    for step in range(1, int(seconds * 2) + 1):
        t = step * 0.5
        for node, line, tl in sim.lines_until(t):
            eng.feed_line(line, f"sim{node}", now=tl)
        eng.step(now=t)
        states[t] = eng.snapshot(now=t)
    return eng, states


def test_all_six_links_at_tx_rate():
    _, s = run(10)
    last = s[10.0]
    assert len(last["nodes"]) == 3 and all(n["status"] == "live" for n in last["nodes"])
    assert len(last["links"]) == 6
    assert all(38 <= l["rate"] <= 42 for l in last["links"]), [l["rate"] for l in last["links"]]
    assert last["rejected_rows"] == 0


def test_scenario_states():
    _, s = run(150)
    assert s[30.0]["activity"]["state"] == "WARMING UP"
    assert s[54.0]["activity"]["state"] == "EMPTY"
    assert s[65.0]["activity"]["state"] == "MOVING"
    assert s[110.0]["activity"]["state"] == "STILL PRESENCE"
    assert s[110.0]["activity"]["source"] == "RADAR"
    assert s[150.0]["activity"]["state"] == "RECENT MOTION"


def test_still_person_does_not_fire_csi():
    still = lambda t: (None, False) if t < 50 else (mesh_sim.np.array([0.3, 0.2]), False)
    _, s = run(110, script=still)
    assert all(not l["event"] for l in s[110.0]["links"])
    assert s[110.0]["activity"]["state"] == "STILL PRESENCE"


def test_motion_near_one_link_ranks_it_highest():
    # pace the middle of the ESP-02 <-> ESP-03 segment; standing *at* a node
    # would disturb every link touching it, which is physically right
    p2, p3 = mesh_sim.node_positions(3)[1:]
    def script(t):
        if t < 50:
            return None, False
        f = 0.25 + 0.5 * abs(((t - 50) / 4) % 2 - 1)
        return p2 * (1 - f) + p3 * f, True
    # calibrated, as the live system runs: deviation from each link's empty room
    _, s = run(66, script=script, engine=MeshEngine(mode="demo", profile=calibrated(3)))
    mean = {}
    for t in [x * 0.5 for x in range(108, 133)]:        # 54 s .. 66 s
        for l in s[t]["links"]:
            mean.setdefault(frozenset((l["rx_id"], l["tx_id"])), []).append(l["level"] or 0.0)
    mean = {k: sum(v) / len(v) for k, v in mean.items()}  # both directions of a pair pooled
    top = max(mean, key=mean.get)
    assert top == {"ESP-02", "ESP-03"}, mean


def test_unplugged_board_goes_tx_only_and_stale_links_drop():
    eng, _ = run(20)
    sim = mesh_sim.MeshSim()
    # past USB_STALE_S (7 s): boards re-announce every 5 s, so a board is not
    # called unplugged on the first quiet moment
    for node, line, t in sim.lines_until(28.0):
        if t > 20 and node != 2:       # ESP-03's receptions stop reaching us
            eng.feed_line(line, f"sim{node}", now=t)
    eng.step(now=28.0)
    snap = eng.snapshot(now=28.0)
    status = {n["id"]: n["status"] for n in snap["nodes"]}
    assert status["ESP-03"] == "tx-only", status
    dead = [l for l in snap["links"] if l["rx_id"] == "ESP-03"]
    assert dead and all(not l["live"] and l["rate"] == 0 for l in dead)


def test_server_websocket_handshake():
    from fastapi.testclient import TestClient
    import mesh_server

    eng, _ = run(5)
    runner = mesh_server.Runner(eng, None)
    client = TestClient(mesh_server.build_app(runner))
    assert client.get("/").status_code == 200
    assert client.get("/api/state").json()["mode"] == "demo"
    with client.websocket_connect("/ws") as ws:       # was HTTP 403 in rank_server once
        msg = ws.receive_json()
    assert msg["type"] == "state" and len(msg["links"]) == 6


def feed_as_laptop(eng, sim, t_end, plugged=1, relay=True):
    """Only board ``plugged`` is on USB. The radar node (0) is on a power bank,
    so its radar reaches the laptop only if the plugged board relays it."""
    for node, line, t in sim.lines_until(t_end):
        if line.startswith("MMWAVE,"):
            if relay:
                eng.feed_line(f"{line},{sim.macs[node]}", f"sim{plugged}", now=t)
        elif node == plugged:
            eng.feed_line(line, f"sim{plugged}", now=t)


def test_two_seated_people_without_radar_is_not_empty():
    """The live situation: two people already seated, radar not reaching us."""
    seated = lambda t: (mesh_sim.np.array([0.0, 0.2]), False)
    sim, eng = mesh_sim.MeshSim(n_nodes=2, script=seated), MeshEngine(expected_nodes=2)
    for step in range(1, 121):
        feed_as_laptop(eng, sim, step * 0.5, relay=False)
        eng.step(now=step * 0.5)
    a = eng.snapshot(now=60.0)["activity"]
    assert a["state"] == "NO MOTION", a      # was EMPTY: a false claim
    assert "occupancy unknown" in a["detail"]
    assert a["people"] is None


def test_relayed_radar_sees_the_seated_people():
    seated = lambda t: (mesh_sim.np.array([0.0, 0.2]), False)
    sim, eng = mesh_sim.MeshSim(n_nodes=2, script=seated), MeshEngine(expected_nodes=2)
    for step in range(1, 121):
        feed_as_laptop(eng, sim, step * 0.5, relay=True)
        eng.step(now=step * 0.5)
    s = eng.snapshot(now=60.0)
    assert s["activity"]["state"] == "STILL PRESENCE", s["activity"]
    assert s["radar"]["node"] == sim.macs[0]               # attributed to the radar node,
    status = {n["mac"]: (n["status"], n["radar"]) for n in s["nodes"]}
    assert status[sim.macs[0]] == ("tx-only", True)        # not the laptop's board
    assert status[sim.macs[1]] == ("rx-only", False)


def test_plugged_in_node_that_hears_nothing():
    """Live 2026-12-01: the radar ESP32 on USB, C3 -> ESP32 direction silent.
    Its local radar lines carry no source, and its boot banner came before the
    host started; the periodic MESH_NODE banner is what identifies it."""
    sim = mesh_sim.MeshSim(n_nodes=2, script=lambda t: (mesh_sim.np.array([0.0, 0.2]), False))
    eng = MeshEngine(expected_nodes=2)
    esp32, c3 = sim.macs
    owners = set()
    for step in range(1, 41):
        t_end = step * 0.5
        for node, line, t in sim.lines_until(t_end):
            if line.startswith("MESH_NODE"):
                continue                          # the boot banner was missed
            if node == 0 and line.startswith("MMWAVE,"):
                eng.feed_line(line, "esp32", now=t)                 # local, no source
                eng.feed_line(f"{line},{esp32}", "c3", now=t)       # relayed by the C3
            elif node == 1 and line.startswith("CSI_DATA"):
                eng.feed_line(line, "c3", now=t)                    # only C3 receives
        if step % 10 == 0:
            eng.feed_line(f"MESH_NODE,{esp32},channel=6,tx_hz=40", "esp32", now=t_end)
        eng.step(now=t_end)
        snap = eng.snapshot(now=t_end)
        if snap["radar"]:
            owners.add(snap["radar"]["node"])
    assert owners == {esp32}, owners                       # never flickers to "unknown"
    nodes = {n["mac"]: n for n in eng.snapshot(now=20.0)["nodes"]}
    assert nodes[esp32]["status"] == "live" and nodes[esp32]["receiving"] is False
    assert nodes[c3]["receiving"] is True


def test_empty_needs_the_radar():
    sim, eng = mesh_sim.MeshSim(n_nodes=2, script=lambda t: (None, False)), MeshEngine(expected_nodes=2)
    for step in range(1, 121):
        feed_as_laptop(eng, sim, step * 0.5, relay=True)
        eng.step(now=step * 0.5)
    a = eng.snapshot(now=60.0)["activity"]
    assert a["state"] == "EMPTY" and "radar sees no target" in a["detail"], a


def test_motion_names_the_zone():
    def walk(t):
        return (None, False) if t < 50 else (mesh_sim.np.array([0.4 * ((t % 4) - 2), 0.1]), True)
    sim, eng = mesh_sim.MeshSim(n_nodes=2, script=walk), MeshEngine(expected_nodes=2)
    for step in range(1, 121):
        feed_as_laptop(eng, sim, step * 0.5, relay=True)
        eng.step(now=step * 0.5)
    a = eng.snapshot(now=60.0)["activity"]
    assert a["state"] == "MOVING" and a["zones"] == ["ESP-01 <-> ESP-02"], a


def sim_rows(sim, t_end, t0=0.0):
    """A simulator run as mesh_record.py rows: (time, port, line)."""
    return [(t0 + t, f"sim{node}", line) for node, line, t in sim.lines_until(t_end)]


def calibrated(n_nodes=2):
    import mesh_calibrate
    empty = mesh_sim.MeshSim(n_nodes=n_nodes, script=lambda t: (None, False), seed=3)
    return mesh_calibrate.build(sim_rows(empty, 90.0), "sim_empty.lines")


def test_calibration_from_an_empty_recording():
    import mesh_calibrate
    profile = calibrated()
    assert len(profile["links"]) == 2
    for cal in profile["links"].values():
        assert cal["threshold"] >= mesh_calibrate.MIN_THRESHOLD and cal["spread"] > 0
    # null control: a second empty run must not look active
    other = mesh_sim.MeshSim(n_nodes=2, script=lambda t: (None, False), seed=11)
    for c in mesh_calibrate.check(profile, sim_rows(other, 90.0)).values():
        assert c["false_active_pct"] < 1.0, c


def test_calibrated_link_stays_moving_through_continuous_motion():
    """The live failure: people moving the whole time never read MOVING,
    because the 45 s baseline became 'moving' itself."""
    walk = lambda t: (mesh_sim.np.array([0.4 * ((t % 4) - 2), 0.1]), True)
    sim = mesh_sim.MeshSim(n_nodes=2, script=walk, seed=5)
    eng = MeshEngine(expected_nodes=2, profile=calibrated())
    states = []
    for step in range(1, 241):          # 2 minutes of non-stop walking
        for node, line, t in sim.lines_until(step * 0.5):
            if not line.startswith("MMWAVE"):        # CSI only: no radar help
                eng.feed_line(line, f"sim{node}", now=t)
        eng.step(now=step * 0.5)
        states.append(eng.activity["state"])
    late = states[20:]                   # after the first 10 s
    assert late.count("MOVING") / len(late) > 0.9, set(late)
    snap = eng.snapshot(now=120.0)
    assert all(l["calibrated"] and l["warm"] == 1.0 for l in snap["links"])
    assert snap["calibration"]["applied"] == 2


def test_falling_rank_counts_as_activity():
    """On the mesh link people push the rank *down*; a one-direction detector
    never fired. Calibrated deviation is direction-free."""
    eng = MeshEngine(expected_nodes=2, profile={"created": "2026-12-01T00:00:00", "frames": 64, "links": {
        "1A:00:00:00:00:01|1A:00:00:00:00:02": {"median": 34.2, "spread": 1.0, "threshold": 4.0}}})
    link = eng.links.setdefault(("1A:00:00:00:00:01", "1A:00:00:00:00:02"),
                                __import__("mesh_engine").Link(
                                    "1A:00:00:00:00:01", "1A:00:00:00:00:02",
                                    __import__("presence_events").EventDetector(0.5, confirm_level=None)))
    link.cal = eng.profile["links"]["1A:00:00:00:00:01|1A:00:00:00:00:02"]
    for rank, active in ((34.0, False), (7.4, True), (40.0, True), (35.5, False)):
        link.rank = rank
        link.level = abs(rank - link.cal["median"]) / link.cal["spread"]
        assert (link.level >= link.cal["threshold"]) is active, rank


def test_radar_motion_alone_reads_moving():
    eng = MeshEngine(expected_nodes=2)
    import mmwave, struct
    def frame(dist):
        body = struct.pack("<BH", 1, dist) + struct.pack("<16H", *([20] * 16))
        return (mmwave.REPORT_HEAD + struct.pack("<H", len(body)) + body + mmwave.REPORT_TAIL).hex()
    t = 0.0
    for i in range(60):                  # 6 s, target walking 40 -> 100 -> 40
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{frame(40 + abs((i % 40) - 20) * 3)}", "p", now=t)
    eng.step(now=t)
    a = eng.snapshot(now=t)
    assert a["activity"]["state"] == "MOVING" and a["activity"]["source"] == "RADAR", a["activity"]
    assert a["radar"]["moving"] is True

    still = MeshEngine(expected_nodes=2)
    t = 0.0
    for i in range(60):                  # a seated person: the distance barely moves
        t += 0.1
        still.feed_line(f"MMWAVE,{int(t*1e6)},{frame(64 + (i % 3))}", "p", now=t)
    still.step(now=t)
    assert still.snapshot(now=t)["activity"]["state"] == "STILL PRESENCE"


def _radar_frame(dist, present=1):
    import mmwave, struct
    body = struct.pack("<BH", present, dist) + struct.pack("<16H", *([20] * 16))
    return (mmwave.REPORT_HEAD + struct.pack("<H", len(body)) + body + mmwave.REPORT_TAIL).hex()


def test_radar_switching_between_two_seated_people_is_not_motion():
    """Sitting recording 2026-12-01: one jump 325 -> 105 read as MOVING."""
    eng = MeshEngine(expected_nodes=2)
    t = 0.0
    for i in range(60):
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame(325 if i < 30 else 105)}", "p", now=t)
        if i % 5 == 4:
            eng.step(now=t)
    assert eng.snapshot(now=t)["activity"]["state"] == "STILL PRESENCE"


def test_relayed_copies_do_not_double_count_radar_changes():
    eng = MeshEngine(expected_nodes=2)
    t = 0.0
    for i in range(40):   # local 100,100,...; relayed copies lag and interleave
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame(100 + (i // 20) * 2)}", "p", now=t)
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame(100 + ((i - 3) // 20) * 2)},1A:00:00:00:00:09",
                      "q", now=t + 0.01)
    d = [x[2] for x in eng.radar_track]
    assert sum(1 for a, b in zip(d, d[1:]) if a != b) == 1


def test_radar_dropout_while_seated_does_not_read_empty():
    """The radar lost both seated people for 9 s; that read EMPTY."""
    eng = MeshEngine(expected_nodes=2)
    t, states = 0.0, []
    for i in range(300):  # 20 s present, 9 s absent, then present again
        t += 0.1
        present = not (200 <= i < 290)
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame(105 if present else 0, int(present))}", "p", now=t)
        if i % 5 == 4:
            eng.step(now=t)
            states.append(eng.activity["state"])
    assert "EMPTY" not in states, states
    # ...but a room that stays empty does clear
    for i in range(200):
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame(0, 0)}", "p", now=t)
    eng.step(now=t)
    assert eng.activity["state"] == "EMPTY"


def test_one_window_over_threshold_is_not_activity():
    eng = MeshEngine(expected_nodes=2, profile={"created": "2026-12-01T00:00:00", "frames": 64, "links": {}})
    import mesh_engine, presence_events
    link = mesh_engine.Link("a", "b", presence_events.EventDetector(0.5, confirm_level=None))
    link.cal = {"median": 34.2, "spread": 0.72, "threshold": 5.94}
    events = []
    for over in (False, True, False, True, True, True, False):
        link.over_run = link.over_run + 1 if over else 0
        events.append(link.over_run >= mesh_engine.ACTIVE_RUN)
    assert events == [False, False, False, False, True, True, False]


def test_two_node_mesh():
    p = mesh_sim.node_positions(2)
    assert p[0][0] < 0 < p[1][0] and abs(p[0][1]) < 1e-9   # left and right
    _, s = run(10, sim=mesh_sim.MeshSim(n_nodes=2))
    last = s[10.0]
    assert len(last["nodes"]) == 2 and len(last["links"]) == 2
    assert all(38 <= l["rate"] <= 42 for l in last["links"])


def test_node_count_endpoint():
    import time
    from fastapi.testclient import TestClient
    import mesh_server

    runner = mesh_server.Runner(MeshEngine(expected_nodes=3, mode="demo"), None)
    runner.sim = mesh_sim.MeshSim(n_nodes=3)
    client = TestClient(mesh_server.build_app(runner))
    for bad in ({"nodes": 4}, {"nodes": 1}, {"nodes": "3"}, {"nodes": True}, {}):
        assert client.post("/api/nodes", json=bad).status_code == 400, bad

    # feed a few seconds of 3-node demo, then switch to 2
    with runner.lock:
        for node, line, t in runner.sim.lines_until(3.0):
            runner.engine.feed_line(line, f"sim{node}", runner.sim_start + t)
    assert len(runner.snapshot()["links"]) == 6
    assert client.post("/api/nodes", json={"nodes": 2}).json() == {"nodes": 2, "mode": "demo"}
    with runner.lock:
        for node, line, t in runner.sim.lines_until(3.0):
            runner.engine.feed_line(line, f"sim{node}", runner.sim_start + t)
    snap = runner.snapshot()
    assert snap["expected_nodes"] == 2
    assert len(snap["nodes"]) == 2 and len(snap["links"]) == 2, "no ghost node from the 3-node run"

    live = mesh_server.Runner(MeshEngine(expected_nodes=3, mode="live"), None)
    TestClient(mesh_server.build_app(live)).post("/api/nodes", json={"nodes": 2})
    assert live.engine.expected_nodes == 2 and live.engine.mode == "live"


def _radar_frame_energy(energy, present=0, dist=0):
    import mmwave, struct
    body = struct.pack("<BH", present, dist) + struct.pack("<16H", *energy)
    return (mmwave.REPORT_HEAD + struct.pack("<H", len(body)) + body + mmwave.REPORT_TAIL).hex()


RADAR_CAL = {"median": [9000, 2100] + [15] * 14, "mad": [300, 100] + [3] * 14, "threshold": 8.0}
EMPTY_E = [9000, 2100] + [15] * 14
SEATED_E = [9000, 2100, 15, 45, 40] + [15] * 11   # gates 3-4 up, as on 2026-12-04


def _radar_engine(energies, step_every=5):
    eng = MeshEngine(expected_nodes=2, profile={"frames": 64, "links": {}, "radar": RADAR_CAL})
    t = 0.0
    for i, e in enumerate(energies):
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame_energy(e)}", "p", now=t)
        if i % step_every == step_every - 1:
            eng.step(now=t)
    return eng, t


def test_calibrated_radar_keeps_a_seated_person_the_module_dropped():
    """Take 01-24-53: module present flag 0 for a minute, gate energy ~2.5x empty."""
    eng, t = _radar_engine([SEATED_E] * 100)
    a = eng.snapshot(now=t)["activity"]
    assert a["state"] == "STILL PRESENCE", a


def test_calibrated_radar_empty_room_reads_empty():
    eng, t = _radar_engine([EMPTY_E] * 100)
    assert eng.snapshot(now=t)["activity"]["state"] == "EMPTY"


def test_one_radar_blip_is_not_presence():
    """01-10-17 at 53.5 s: a single window touching the threshold held 15 s.
    A 0.3 s blip stays under the 90th percentile of a 6 s window."""
    seq = [EMPTY_E] * 80 + [SEATED_E] * 3 + [EMPTY_E] * 40
    eng, t = _radar_engine(seq, step_every=5)
    assert eng.snapshot(now=t)["activity"]["state"] == "EMPTY"



def test_calibrated_radar_does_not_claim_empty_before_its_window_fills():
    """Restart 2026-12-04 with 4 people in the room read EMPTY for ~2 s."""
    eng, t = _radar_engine([EMPTY_E] * 10, step_every=5)     # 1 s of reports
    assert eng.snapshot(now=t)["activity"]["state"] == "WARMING UP"



def test_corrupt_mac_rows_do_not_create_nodes():
    """2026-12-04: a spliced serial row made a 4th node out of CSI numbers."""
    sim = mesh_sim.MeshSim()
    eng = MeshEngine(mode="demo")
    good = None
    for node, line, t in sim.lines_until(2.0):
        eng.feed_line(line, f"sim{node}", now=t)
        if line.startswith("CSI_DATA,"):
            good = line
    parts = good.split(",", 3)
    junk_rx = ",".join(["CSI_DATA", "16 -17 16 -17 " + parts[1], parts[2], parts[3]])
    junk_tx = ",".join(["CSI_DATA", parts[1], "1A:B8:15:53:56:900 7 -28", parts[3]])
    before = set(eng.nodes)
    eng.feed_line(junk_rx, "sim0", now=2.1)
    eng.feed_line(junk_tx, "sim0", now=2.1)
    eng.feed_line("MESH_NODE,1A:D1:F9:37:6 -18 -14,channel=13,tx_hz=40", "sim0", now=2.1)
    assert set(eng.nodes) == before, set(eng.nodes) - before



def test_snapshot_reports_calibrated_presence_not_the_module_flag():
    """The page reads radar.present: it must not show NO TARGET while the
    engine says STILL PRESENCE (module flag 0, calibrated energy high)."""
    eng, t = _radar_engine([SEATED_E] * 100)
    r = eng.snapshot(now=t)["radar"]
    assert r["present"] is True and r["module_present"] is False



def test_seated_person_at_startup_never_reads_empty():
    eng = MeshEngine(expected_nodes=2, profile={"frames": 64, "links": {}, "radar": RADAR_CAL})
    t, states = 0.0, []
    for i in range(120):
        t += 0.1
        eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame_energy(SEATED_E)}", "p", now=t)
        if i % 5 == 4:
            eng.step(now=t)
            states.append(eng.activity["state"])
    assert "EMPTY" not in states, states



def test_silent_board_is_reset_then_keeps_reading():
    """2026-12-04: the USB board froze; the page sat on NO SIGNAL for minutes."""
    import threading, time
    import mesh_server

    class FakeSerial:
        def __init__(self):
            self.calls, self.rts_pulses, self._rts = 0, 0, False
            self.dtr = True
        @property
        def rts(self):
            return self._rts
        @rts.setter
        def rts(self, v):
            if v and not self._rts:
                self.rts_pulses += 1
            self._rts = v
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def readline(self):
            self.calls += 1
            time.sleep(0.02)
            # a few lines, then silence (frozen) until a reset, then lines again
            if self.calls <= 3 or self.rts_pulses:
                return b"MESH_NODE,1A:D1:F9:37:63:F4,channel=13,tx_hz=40\n"
            return b""

    fake = FakeSerial()
    runner = mesh_server.Runner(MeshEngine(expected_nodes=3, mode="live"), None)
    runner.reset_after = 0.3
    th = threading.Thread(target=runner.serial_loop, args=("p", 460800, lambda: fake), daemon=True)
    th.start()
    time.sleep(1.2)
    runner.running = False
    th.join(2)
    assert fake.rts_pulses == 1, fake.rts_pulses        # reset once, not in a loop
    assert runner.resets == {"p": 1}
    assert fake.dtr is False and fake.rts is False        # left in normal-run state



def test_history_segments_and_replay_from_the_session_log():
    import json, tempfile, pathlib
    import mesh_server
    tmp = pathlib.Path(tempfile.mkdtemp())
    log = tmp / "x-mesh-session.jsonl"
    states = ["EMPTY"] * 4 + ["MOVING"] * 6 + ["STILL PRESENCE"] * 4
    with log.open("w") as fh:
        for i, st in enumerate(states):
            fh.write(json.dumps({"t": 1000.0 + i * 0.5, "activity": {"state": st}, "k": i}) + "\n")
    import os
    os.utime(log, (1006.0, 1006.0))
    runner = mesh_server.Runner(MeshEngine(expected_nodes=3, mode="live"), None)
    assert runner.load_history(tmp, now=1006.0) == len(states)
    h = runner.history(60, now=1006.9)
    assert [s[2] for s in h["segments"]] == ["EMPTY", "MOVING", "STILL PRESENCE"], h
    assert h["segments"][1][0] == 1002.0 and h["segments"][1][1] == 1005.0
    snap = runner.snapshot_at(1003.2)                  # replay: the step at or before t
    assert snap["k"] == 6 and snap["activity"]["state"] == "MOVING"
    assert runner.snapshot_at(999.0) is None



def test_sleep_zone_presence_uses_zone_energy_not_the_walkers_distance():
    """Live test 2026-12-04: one person still in the bed zone, one walking further
    away. The module reports the walker's distance; the zone must still see the
    still person (it read AWAY 53% of a minute when zone presence used it)."""
    def run(zone):
        eng = MeshEngine(expected_nodes=2, profile={"frames": 64, "links": {}, "radar": RADAR_CAL})
        eng.set_sleep_zone(zone)
        t = 0.0
        for i in range(120):
            t += 0.1
            e = list(SEATED_E); e[7] = 200          # walker's echo at ~5 m
            eng.feed_line(f"MMWAVE,{int(t*1e6)},{_radar_frame_energy(e, present=1, dist=500)}", "p", now=t)
            if i % 5 == 4:
                eng.step(now=t)
        return eng.snapshot(now=t)["sleep"]["label"]
    assert run((2.1, 3.5)) == "RESTING"     # gates 3-4: the still person
    assert run((9.0, 10.0)) == "AWAY"       # nobody's energy out there


def _swing_state(level_at, dist_at=None):
    """Engine state after 20 s of a person at gate 3 whose echo strength is level_at(t).

    dist_at(t) is the distance the module reports; without it the module sees no target."""
    eng = MeshEngine(expected_nodes=2, profile={"frames": 64, "links": {}, "radar": RADAR_CAL})
    for i in range(1, 201):
        t = i * 0.1
        energy = [20] * 16
        energy[3] = level_at(t)
        target = (0, 0) if dist_at is None else (1, dist_at(t))
        eng.feed_line(f"MMWAVE,{int(t * 1e6)},{_radar_frame_energy(energy, *target)}", "p", now=t)
        if i % 5 == 0:
            eng.step(now=t)
    return eng.activity["state"]


def test_swinging_echo_is_motion_and_a_steady_one_is_not():
    assert _swing_state(lambda t: 1500 if int(t / 2) % 2 else 300) == "MOVING"
    assert _swing_state(lambda t: 800) == "STILL PRESENCE"
    # fast flicker averages out inside each second: micro-motion, not walking
    assert _swing_state(lambda t: 1000 if int(t * 10) % 2 else 600) == "STILL PRESENCE"


def test_swinging_echo_at_one_held_distance_is_standing_still():
    swinging = lambda t: 1500 if int(t / 2) % 2 else 300
    assert _swing_state(swinging, lambda t: 129) == "STILL PRESENCE"      # 0.5 m, 2026-12-25
    assert _swing_state(swinging, lambda t: 129 + 30 * (int(t / 2) % 2)) == "MOVING"


def test_changing_distance_is_motion_without_a_swinging_echo():
    assert _swing_state(lambda t: 800, lambda t: 390 + 25 * (int(t / 1.5) % 4)) == "MOVING"
    # two distances taking turns is the module switching targets, not a walk
    assert _swing_state(lambda t: 800, lambda t: 325 if int(t / 2) % 2 else 105) == "STILL PRESENCE"


def test_fluctuating_power_is_motion_without_any_calibration():
    sim = mesh_sim.MeshSim(n_nodes=2, script=lambda t: (None, False))
    eng = MeshEngine(expected_nodes=2)
    for node, line, t in sim.lines_until(4.0):
        if line.startswith("CSI_DATA"):
            eng.feed_line(line, f"sim{node}", now=t)
    eng.step(now=4.0)
    link = next(iter(eng.links.values()))
    assert link.rssi_std < 1.2 and not link.event
    for i in range(len(link.rssi)):
        link.rssi[i] += 6 * (i // 16 % 2)          # a body crossing the path
    eng.step(now=4.0)
    eng.step(now=4.0)
    assert link.event


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
