"""Automatic calibration: decision logic on synthetic radar energy and link ranks.

    csi_env/bin/python har/test_auto_calibrate.py

Detection performance on real recordings is autocal_eval.py's job.
"""

import json
import pathlib
import sys
import tempfile

import numpy as np

import auto_calibrate as ac
import mesh_sim
from mesh_engine import MeshEngine

sys.path.insert(0, str(pathlib.Path(__file__).parent / "dashboard"))

KEY = ("1A:00:00:00:00:01", "1A:00:00:00:00:02", 13)
NAME = f"{KEY[0]}|{KEY[1]}"


class Room:
    """Drives an AutoCalibrator directly: radar at 10 Hz, a step every 0.5 s."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.auto = ac.AutoCalibrator()
        self.t = 0.0
        self.updates = []

    def spend(self, seconds, person=False, rank=17.0, radar=True, still_echo=0):
        for _ in range(int(seconds * 2)):
            for k in range(5):
                if radar:
                    energy = self.rng.integers(14, 26, 16) + still_echo
                    if person:
                        energy = energy + self.rng.integers(0, 200, 16)
                    self.auto.add_radar(self.t + k * 0.1, tuple(energy))
            self.t += 0.5
            if self.auto.step(self.t, {KEY: rank + self.rng.normal(0, 1.5)}):
                self.updates.append(self.t)
        return self

    def median(self):
        return self.auto.profile["links"][NAME]["median"]


def test_calibrates_after_enough_empty_room():
    room = Room().spend(100)
    assert not room.updates and room.auto.snapshot()["state"] == "learning"
    room.spend(80)
    assert room.updates and abs(room.median() - 17) < 0.6
    assert room.auto.snapshot()["state"] == "provisional"
    room.spend(520)
    assert room.auto.snapshot()["state"] == "ready"


def test_never_calibrates_on_a_person():
    room = Room().spend(900, person=True, rank=6.0)
    assert not room.updates and not room.auto.ranks


def test_nothing_near_a_visit_is_kept():
    # ranks fall 10 s before the radar notices and recover 10 s after it goes quiet
    room = Room().spend(200)
    room.spend(10, rank=5.0).spend(60, person=True, rank=5.0).spend(10, rank=5.0).spend(200)
    assert min(room.auto.ranks[KEY]) > 10


def test_no_radar_means_no_calibration():
    room = Room().spend(600, radar=False)
    assert not room.updates and room.auto.snapshot()["room"] == "unknown"


def test_moved_board_starts_over():
    room = Room().spend(700).spend(120, rank=8.0)
    assert room.auto.moves == 1 and abs(room.median() - 8) < 0.6
    assert max(room.auto.ranks[KEY]) < 14                 # nothing from the old place


def test_moved_radar_starts_over():
    room = Room().spend(400).spend(150, still_echo=300)   # a wall echo: strong but steady
    assert room.auto.moves == 1 and room.auto.profile["radar"]["median"][5] > 250


def test_slow_drift_is_followed_without_starting_over():
    room = Room().spend(600)
    for i in range(20):
        room.spend(60, rank=17.0 - 0.1 * i)
    assert room.auto.moves == 0 and abs(room.median() - 15.5) < 0.7


def play(eng, sim, start, stop):
    for step in range(int(start * 2) + 1, int(stop * 2) + 1):
        for node, line, t in sim.lines_until(step * 0.5):
            eng.feed_line(line, f"sim{node}", now=t)
        eng.step(now=step * 0.5)
    return eng.snapshot(now=stop)


def test_engine_learns_then_uses_it():
    script = lambda t: (None, False) if t < 165 else (np.array([0.4, 0.5]), False)
    eng = MeshEngine(mode="demo", expected_nodes=2, auto=ac.AutoCalibrator())
    sim = mesh_sim.MeshSim(n_nodes=2, tx_hz=20, script=script)
    early = play(eng, sim, 0, 5)
    assert early["activity"]["state"] == "WARMING UP"     # nothing has vouched for "empty" yet
    learnt = play(eng, sim, 5, 160)
    assert learnt["auto_calibration"]["state"] == "provisional"
    assert all(l["calibrated"] for l in learnt["links"]) and learnt["radar"]["calibrated"]
    assert learnt["activity"]["state"] == "EMPTY"
    assert play(eng, sim, 160, 180)["activity"]["state"] == "STILL PRESENCE"
    json.dumps(learnt)                                    # the page receives this


def test_server_flag_ignores_the_saved_profile():
    import mesh_server
    assert mesh_server.parse_args(["--demo"]).auto_calibrate is False
    assert mesh_server.parse_args(["--demo", "--auto-calibrate"]).auto_calibrate is True
    runner = mesh_server.Runner(MeshEngine(mode="demo", auto=ac.AutoCalibrator()), None)
    runner.set_nodes(2)
    assert runner.engine.auto is not None and runner.engine.profile is None


def test_update_callback_gets_a_profile_the_server_can_reload():
    room = Room()
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "auto.json"
        room.auto.on_update = lambda p: path.write_text(json.dumps(p))
        room.spend(200)
        eng = MeshEngine(profile=json.loads(path.read_text()))
    assert eng.profile and eng.radar_cal


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
