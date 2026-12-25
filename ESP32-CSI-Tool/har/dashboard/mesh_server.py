#!/usr/bin/env python
"""Tactical-map dashboard for the ESP-NOW mesh (+ mmWave radar).

Live, one port per board that is plugged into this machine:

    csi_env/bin/python har/dashboard/mesh_server.py \
        --ports /dev/cu.usbserial-A /dev/cu.usbserial-B /dev/cu.usbserial-C

No hardware -- synthetic serial lines through the same engine, labelled
SIMULATED on the page:

    csi_env/bin/python har/dashboard/mesh_server.py --demo

Then open http://127.0.0.1:8002. Live sessions append one JSON object per step
to ``logs/<timestamp>-mesh-session.jsonl``; demo sessions are not logged.

A board on a power bank still transmits, so the links *into* plugged-in boards
from it appear, but its own receptions never reach this machine. The page shows
such a node as TX-ONLY.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import datetime as dt
import json
import pathlib
import re
import sys
import threading
import time

# Module scope on purpose: with ``from __future__ import annotations`` FastAPI
# resolves the ``socket: WebSocket`` annotation from module globals, and an
# import inside a function turns every WebSocket handshake into HTTP 403
# (see rank_server.build_app).
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from auto_calibrate import AutoCalibrator  # noqa: E402
from mesh_engine import MeshEngine, STEP_S  # noqa: E402
from mesh_sim import MeshSim  # noqa: E402

LOGDIR = HERE.parent.parent.parent / "logs"
MESH_BAUD = 460800
ALLOWED_NODES = (2, 3)   # the page asks for this on entry
PROFILE = HERE.parent / "rooms" / "mesh" / "profile.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Tactical-map dashboard for the CSI mesh.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ports", nargs="+", help="serial port of each plugged-in board")
    src.add_argument("--demo", action="store_true", help="simulated mesh, no hardware")
    ap.add_argument("--nodes", type=int, default=3, choices=ALLOWED_NODES,
                    help="boards in the mesh until the page asks (default 3)")
    ap.add_argument("--baud", type=int, default=MESH_BAUD)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 exposes an unauthenticated stream to the network")
    ap.add_argument("--http-port", type=int, default=8002)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--reset-after", type=float, default=RESET_AFTER_S,
                    help="reset a board that has sent nothing for this many seconds (0 = never)")
    ap.add_argument("--sleep-zone", default=None, metavar="FROM-TO",
                    help="metres from the radar where the bed is, e.g. 1.0-2.5 (default: whole range)")
    ap.add_argument("--activity-model", default=None, metavar="PKL",
                    help="experimental: show live activity labels from har/activity_live.py's model")
    ap.add_argument("--profile", default=str(PROFILE),
                    help="link calibration from mesh_calibrate.py (live mode only)")
    ap.add_argument("--auto-calibrate", action="store_true",
                    help="ignore --profile and learn the room whenever the radar sees it empty "
                         "(saved to logs/calibration/, never over --profile)")
    return ap.parse_args(argv)


# A board on laptop USB froze three times on 2026-12-04 (radar + ESP32 on one
# port): the port stayed open, nothing arrived, and the page sat on NO SIGNAL
# until the port was reopened -- which resets the ESP32. The boards print ~70
# lines/s, so a few seconds of silence is never normal.
RESET_AFTER_S = 6.0
RESET_PULSE_S = 0.12


def reset_board(ser) -> None:
    """Pulse EN through the USB-serial RTS line (DTR high keeps IO0 high: normal boot)."""
    ser.dtr = False
    ser.rts = True
    time.sleep(RESET_PULSE_S)
    ser.rts = False


HISTORY_S = 24 * 3600     # how far back the timeline and replay reach
_T_RE = re.compile(rb'"t": ([0-9.]+)')
_STATE_RE = re.compile(rb'"activity": \{"state": "([^"]+)"')


class Runner:
    """Owns the engine, its lock, the input threads and the session log."""

    def __init__(self, engine: MeshEngine, log_path: pathlib.Path | None):
        self.engine = engine
        self.lock = threading.Lock()
        self.running = True
        self.port_status: dict = {}
        self.sim: MeshSim | None = None
        self.sim_start = time.time()
        self.log = log_path.open("a") if log_path else None
        self.log_path = log_path
        self.reset_after = RESET_AFTER_S
        self.resets: dict = {}
        # Time index over the session logs: one entry per logged step, so the
        # page can draw the activity timeline and replay any past moment.
        self.idx_t: list = []
        self.idx_state: list = []
        self.idx_loc: list = []          # (path, byte offset) of that step's snapshot
        self.idx_lock = threading.Lock()
        self.activity = None             # optional LiveActivity (--activity-model), experimental

    def feed(self, line: str, port: str, now: float | None = None) -> None:
        with self.lock:
            self.engine.feed_line(line, port, now)
        if self.activity is not None:
            self.activity.feed(line, now if now is not None else time.time())

    def snapshot(self) -> dict:
        with self.lock:
            snap = self.engine.snapshot()
        snap["ports"] = dict(self.port_status)
        snap["board_resets"] = dict(self.resets)
        if self.activity is not None:
            snap["activity_model"] = self.activity.snapshot()
        return snap

    def step_loop(self) -> None:
        while self.running:
            started = time.time()
            with self.lock:
                self.engine.step(started)
                snap = self.engine.snapshot(started) if self.log else None
            if snap is not None:
                snap["wall_time"] = dt.datetime.now().isoformat(timespec="milliseconds")
                snap.pop("events", None)
                line = json.dumps(snap) + "\n"
                offset = self.log.tell()
                self.log.write(line)
                self.log.flush()
                self._index(snap["t"], snap["activity"]["state"], (self.log_path, offset))
            time.sleep(max(STEP_S - (time.time() - started), 0.0))

    def serial_loop(self, port: str, baud: int, opener=None) -> None:
        import serial  # pyserial

        opener = opener or (lambda: serial.Serial(port, baud, timeout=0.5))
        while self.running:
            try:
                with opener() as ser:
                    self.port_status[port] = "open"
                    last = time.time()
                    while self.running:
                        raw = ser.readline()
                        if raw:
                            last = time.time()
                            self.feed(raw.decode("ascii", errors="replace").strip(), port)
                        elif self.reset_after and time.time() - last > self.reset_after:
                            n = self.resets[port] = self.resets.get(port, 0) + 1
                            print(f"{port}: silent {time.time() - last:.0f} s, resetting the board "
                                  f"(reset {n} this session)", flush=True)
                            self.port_status[port] = f"reset after silence ({n})"
                            reset_board(ser)
                            last = time.time()
            except (serial.SerialException, OSError) as exc:
                # Unplugged or busy: keep the dashboard up and retry.
                self.port_status[port] = f"error: {exc}"
                time.sleep(2.0)

    # -- history ------------------------------------------------------------

    def _index(self, t: float, state: str, loc: tuple) -> None:
        with self.idx_lock:
            if self.idx_t and t < self.idx_t[-1]:
                return                       # out of order (clock step): skip
            self.idx_t.append(t)
            self.idx_state.append(state)
            self.idx_loc.append(loc)
            cut = bisect.bisect_left(self.idx_t, t - HISTORY_S)
            if cut > 1000:                   # trim in batches, not every step
                del self.idx_t[:cut], self.idx_state[:cut], self.idx_loc[:cut]

    def load_history(self, logdir: pathlib.Path, now: float | None = None) -> int:
        """Index the last HISTORY_S of earlier session logs, so the timeline
        survives a server restart. Reads offsets and two fields per line, not
        the whole JSON."""
        now = time.time() if now is None else now
        n = 0
        for path in sorted(logdir.glob("*-mesh-session.jsonl")):
            if path == self.log_path or path.stat().st_mtime < now - HISTORY_S:
                continue
            with path.open("rb") as fh:
                offset = 0
                for raw in fh:
                    mt, ms = _T_RE.search(raw), _STATE_RE.search(raw)
                    if mt and ms and float(mt.group(1)) >= now - HISTORY_S:
                        self._index(float(mt.group(1)), ms.group(1).decode(), (path, offset))
                        n += 1
                    offset += len(raw)
        return n

    def history(self, seconds: float, now: float | None = None) -> dict:
        """State segments [start, end, state] over the last `seconds`."""
        now = time.time() if now is None else now
        lo = now - seconds
        segs: list = []
        with self.idx_lock:
            i = max(bisect.bisect_left(self.idx_t, lo) - 1, 0)
            prev_t = None
            for t, st in zip(self.idx_t[i:], self.idx_state[i:]):
                t0 = max(t, lo)
                # a gap of more than 5 s in the log is time the server was not running
                if segs and prev_t is not None and t - prev_t > 5.0:
                    segs[-1][1] = prev_t + 0.5
                    segs.append([t0, t0, st])
                elif segs and segs[-1][2] == st:
                    segs[-1][1] = t
                else:
                    if segs:
                        segs[-1][1] = t0
                    segs.append([t0, t0, st])
                prev_t = t
            if segs and prev_t is not None and now - prev_t < 5.0:
                segs[-1][1] = now
        return {"now": now, "from": lo, "segments": [[round(a, 2), round(b, 2), s] for a, b, s in segs if b > a]}

    def snapshot_at(self, t: float) -> dict | None:
        """The logged snapshot at or just before time t."""
        with self.idx_lock:
            i = bisect.bisect_right(self.idx_t, t) - 1
            if i < 0:
                return None
            path, offset = self.idx_loc[i]
        with open(path, "rb") as fh:
            fh.seek(offset)
            snap = json.loads(fh.readline())
        snap.setdefault("events", [])
        return snap

    def set_nodes(self, n: int) -> None:
        """The page's "how many ESPs?" answer.

        Live: only changes how many slots and links the page expects; the
        nodes shown are still whatever actually reports in. Demo: restarts the
        simulation with n boards, since the simulated room *is* the setup.
        """
        with self.lock:
            if self.engine.mode == "demo":
                self.engine = MeshEngine(expected_nodes=n, mode="demo",
                                         auto=AutoCalibrator() if self.engine.auto else None)
                self.sim = MeshSim(n_nodes=n)
                self.sim_start = time.time()
            else:
                self.engine.expected_nodes = n

    def demo_loop(self) -> None:
        while self.running:
            # generate and feed under one lock, so a node-count change can
            # never feed the old simulation's lines into the new engine
            with self.lock:
                start = self.sim_start
                for node, line, t in self.sim.lines_until(time.time() - start):
                    self.engine.feed_line(line, f"sim{node}", start + t)
            time.sleep(0.02)

    def close(self) -> None:
        self.running = False
        if self.log:
            self.log.close()


def build_app(runner: Runner) -> FastAPI:
    app = FastAPI(title="CSI mesh - tactical map")
    page = HERE / "static" / "mesh.html"

    @app.get("/")
    async def index():
        # no-cache: the browser revalidates on every load, so an edited page is never served stale
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/api/state")
    async def state():
        return JSONResponse(runner.snapshot())

    @app.get("/api/history")
    async def history(seconds: float = 3600.0):
        return JSONResponse(runner.history(min(max(seconds, 60.0), HISTORY_S)))

    @app.get("/api/at")
    async def at(t: float):
        snap = runner.snapshot_at(t)
        return JSONResponse(snap if snap is not None else {"error": "no logged data at that time"},
                            status_code=200 if snap is not None else 404)

    @app.post("/api/sleep_zone")
    async def set_sleep_zone(body: dict):
        z = body.get("zone_m")
        if z is not None:
            ok = (isinstance(z, list) and len(z) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in z)
                  and 0 <= z[0] < z[1] <= 12)
            if not ok:
                return JSONResponse({"error": "zone_m must be [from, to] in metres, 0 <= from < to <= 12, or null"},
                                    status_code=400)
        with runner.lock:
            runner.engine.set_sleep_zone(tuple(z) if z else None)
        return JSONResponse({"zone_m": z})

    @app.post("/api/nodes")
    async def set_nodes(body: dict):
        n = body.get("nodes")
        if type(n) is not int or n not in ALLOWED_NODES:   # bool is an int subclass
            return JSONResponse({"error": f"nodes must be one of {list(ALLOWED_NODES)}"},
                                status_code=400)
        runner.set_nodes(n)
        return JSONResponse({"nodes": n, "mode": runner.engine.mode})

    @app.websocket("/ws")
    async def stream(socket: WebSocket):
        await socket.accept()
        try:
            while True:
                await socket.send_json({"type": "state", **runner.snapshot()})
                await asyncio.sleep(STEP_S)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app


def main(argv=None) -> int:
    args = parse_args(argv)
    mode = "demo" if args.demo else "live"
    profile = None
    if args.auto_calibrate:
        print("automatic calibration: leave the room empty for a few minutes", flush=True)
    elif mode == "live" and pathlib.Path(args.profile).exists():
        profile = json.loads(pathlib.Path(args.profile).read_text())
        print(f"calibration: {args.profile} ({len(profile.get('links', {}))} links, "
              f"made {profile.get('created')})", flush=True)
    elif mode == "live":
        print("no calibration: links use the 45 s change detector until "
              "mesh_calibrate.py is run on an empty-room recording", flush=True)
    engine = MeshEngine(expected_nodes=args.nodes, mode=mode, profile=profile,
                        auto=AutoCalibrator() if args.auto_calibrate else None)

    log_path = None
    if mode == "live" and not args.no_log:
        LOGDIR.mkdir(exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        log_path = LOGDIR / f"{stamp}-mesh-session.jsonl"
        if engine.auto:
            cal_path = LOGDIR / "calibration" / f"{stamp}_auto_profile.json"
            cal_path.parent.mkdir(exist_ok=True)
            engine.auto.on_update = lambda p: cal_path.write_text(json.dumps(p, indent=2) + "\n")
    runner = Runner(engine, log_path)
    runner.reset_after = args.reset_after
    if args.activity_model:
        from activity_live import LiveActivity
        runner.activity = LiveActivity(args.activity_model)
        threading.Thread(target=runner.activity.loop, daemon=True).start()
        print(f"activity model (experimental): {args.activity_model}", flush=True)
    if args.sleep_zone:
        lo, hi = (float(x) for x in args.sleep_zone.split("-"))
        engine.set_sleep_zone((lo, hi))
    if mode == "live" and LOGDIR.exists():
        n = runner.load_history(LOGDIR)
        print(f"history: indexed {n} logged steps from the last 24 h", flush=True)

    if args.demo:
        runner.sim = MeshSim(n_nodes=args.nodes)
        threading.Thread(target=runner.demo_loop, daemon=True).start()
    else:
        for port in args.ports:
            runner.port_status[port] = "opening"
            threading.Thread(target=runner.serial_loop, args=(port, args.baud),
                             daemon=True).start()
    threading.Thread(target=runner.step_loop, daemon=True).start()

    import uvicorn

    print(f"\nmesh dashboard ({mode}) on http://{args.host}:{args.http_port}   (Ctrl-C to stop)",
          flush=True)
    if log_path:
        print(f"logging to {log_path}", flush=True)
    try:
        uvicorn.run(build_app(runner), host=args.host, port=args.http_port, log_level="warning")
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
