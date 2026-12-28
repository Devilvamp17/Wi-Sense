# CLAUDE.md

Context for any Claude (or person) picking up this repo. Read this first, then
`README.md` and `docs/`.

## Rules

- **Commits and pushes: no AI co-author.** Never add a `Co-Authored-By: Claude ...`
  line (or any "Generated with Claude Code" footer) to commit messages or PR
  descriptions. Commits are authored by the human running the session only.
- Nothing is claimed without a null control and a held-out test (`docs/METHODS.md`).
  The UI and docs state limits plainly: CSI detects **motion**, not still presence,
  and does not count people.
- Run every command from `ESP32-CSI-Tool/` unless stated otherwise.
- Stop the live dashboard before flashing or recording: it holds the serial port
  (flash fails with `StopIteration`).
- `mesh.html` is a **room view**, not a landscape: a flat floor with a fine grid,
  a skeleton room around the boards (wireframe walls with studs, a door outline
  per side wall, metre rulers on the floor), towers, link arcs, the radar ring and
  the person figure. Everything drawn on the map must carry data. Do not bring
  back decorative scenery (the procedural mountain range, cloud sea, glowing rim
  ring and dotted "starfield" were removed on 2026-12-04 for that reason).
  The HUD hides engineering readouts (MACs, dBm, link sigma, radar gates) behind
  the **Details** button; keep the default view free of them.

## What the project is

Capstone: sensing people in a room from Wi-Fi Channel State Information (CSI) on
cheap ESP32 boards, fused with a 24 GHz mmWave radar.

Two generations live in the repo:

1. **Single-ESP32 passive sniffer (older, Aug 2026).** One board sniffs a router
   on channel 6. Code: `ESP32-CSI-Tool/passive/`, `har/dashboard/rank_server.py`
   (port 8001). Documented in `README.md` and `docs/`. Finding: motion works,
   still presence and counting do not.
2. **ESP-NOW mesh + radar (current, Dec 2026).** Three ESP32s broadcast ESP-NOW
   to each other on channel 13 (no router). Each board records CSI of the frames
   the others send, giving directed links. The radar sees still people.
   A Three.js "tactical map" dashboard shows it all. **This is what is being
   worked on.**

## Mesh architecture

```
 ESP-01 (power bank)          ESP-03 (power bank)
        \  ESP-NOW ch13, 40 Hz  /
         \                     /
          ESP-02 (radar board, on laptop USB)
            |  UART2 GPIO16/17 <- S3KM1110 mmWave radar (10 Hz)
            |  USB serial 460800 baud
            v
  mesh_server.py (FastAPI) -> MeshEngine -> /api/state, /ws -> mesh.html
```

### Firmware: `ESP32-CSI-Tool/mesh/`

- `main/main.cc`: one image for every board. Each node takes the mesh MAC
  `1A:<last 5 bytes of factory MAC>` and broadcasts ESP-NOW at
  `CONFIG_MESH_TX_HZ` (40). The CSI callback keeps only frames from the `0x1A`
  prefix. The radar node appends its latest radar frame to its ESP-NOW payload,
  so a radar on a power-bank board still reaches the laptop through whichever
  board is on USB.
- Serial lines it prints:
  - `CSI_DATA,<receiver mac>,<transmitter mac>,<rssi>,...`: one per received frame
  - `MMWAVE,<us>,<frame hex>[,<source mac>]`: local radar frame, or a relayed one
  - `MESH_NODE,<mac>,channel=13,tx_hz=40`: announce, every 5 s
- `_components/mmwave_component.h`: radar driver on UART2 (radar TX→GPIO16,
  RX→GPIO17, 3V3, GND). Classic ESP32 only; the C3 build compiles it out.
- `main/Kconfig.projbuild`: channel 13, 40 Hz. 40 Hz × 2 peers ≈ 80 rows/s,
  which fits 460800 baud. 921600 garbles on the CH9102 under macOS.
- `flash.sh esp32|esp32c3 [port]`: separate build dir and sdkconfig per target.
  Never run a bare `idf.py build` in `mesh/`.

### Host: `ESP32-CSI-Tool/har/`

| File | Role |
|---|---|
| `mesh_engine.py` | Live state: nodes, directed links, radar, activity. Per link: last 64 CSI frames → drop null/pilot bins → Hampel → `effective_rank`. Calibrated: active while `|rank − empty median| / spread ≥ threshold`. Uncalibrated: 6 s vs 45 s contrast, catches motion onset only. A disturbed link while the radar sees someone and its energy has been quiet for 4 s reads STILL PRESENCE ("someone still near <link>"), not MOVING: a still person sitting on a link keeps it above baseline (2026-12-04 takes: seated-on-link 0% → 58–87% still, walking unchanged ≥ 94% moving, empty unchanged). |
| `dashboard/mesh_server.py` | FastAPI server. `--ports <port...>` (live), `--demo` (simulated), `--nodes 2\|3`, `--http-port` (default 8002), `--profile`, `--reset-after` (seconds of silence before it resets a USB board via RTS; default 6, 0 = never), `--sleep-zone FROM-TO` (metres from the radar where the bed is). Routes: `GET /`, `GET /api/state`, `GET /api/history?seconds=` (state segments for the timeline), `GET /api/at?t=` (the logged snapshot at a past moment, for replay), `POST /api/sleep_zone`, `POST /api/nodes`, `WS /ws`. Logs to `logs/`; on start it indexes the last 24 h of session logs so the timeline survives a restart. |
| `dashboard/static/mesh.html` | Single-file Three.js dashboard: flat room floor (grid inside a wall outline sized from the board layout; disturbed links glow and rise along their path), towers per board, link arcs, radar ring, person figure. Bottom: view modes (Tour / Overview / Top-down / Close-up) and a timeline ribbon (1 h / 24 h) whose scrubber replays any logged moment; left: Activity KPIs (occupied %, motion events, since motion). Links are named zones (click to rename, `mesh.zones` in localStorage) with delivery = rate ÷ 40. HUD: room status with People (`0` / `1+`, or the engine's count once it has one) and time in state, sensors, links, nodes, a Details toggle, Info and Findings. Board positions come from distances saved in localStorage (`mesh.layout.v3`, editable via **Change** in the Nodes panel). The radar board is the apex, drawn behind the other two. |
| `mmwave.py` | Decodes S3KM1110 report frames (`F4 F3 F2 F1 … F8 F7 F6 F5`). Distance is raw units; not tape-verified. |
| `mesh_record.py` | Records raw serial lines with a human-stated label → `har/recordings/mesh/<ts>_<label>.lines` (not tracked in git). |
| `mesh_calibrate.py` | Empty-room recording(s) → `har/rooms/mesh/profile.json` (tracked). `--check <second empty>` is the null control. |
| `mesh_sim.py`, `mesh_check.py` | Simulator for `--demo`; quick link-health check. |
| `sleep_rule.py` | Rest / sleep labels (AWAY, AWAKE, RESTING, LIKELY ASLEEP, RESTLESS) from radar movement, actigraphy-style: a second with relative energy change > 0.15 is a movement second, a 30 s epoch with ≥ 5 is moving, still 20 min while present reads as asleep (dated from the start of the stillness). Uses radar energy change, not the engine's MOVING state, which fires for a still person sitting on a link. Describes a zone (bed distance band), never a person; zone presence comes from the zone gates' energy, not the module's single distance (which follows a walker). A zone only isolates someone if others stay at least one gate (0.7 m) nearer or farther from the radar. Thresholds from the 2026-12-04 takes; not yet scored on an overnight recording. |
| `test_mesh_engine.py`, `test_mmwave.py`, `test_sleep_rule.py` | Tests (31 + 5 + 5). |
| `espfi_v2.py`, `espfi_v2_round2.py`, `espfi_authors_models.py`, `benchmark_espfi.py` | Activity-recognition comparison on the public ESP-Fi HAR set (person-disjoint: test = participant 1). Models ranked by leave-one-person-out CV over participants 2-8 (490 files). Old pipeline 53.9%, MultiRocket on relative amplitude 74.7% (p < 0.001), authors' LSTM 41-51% on participant 1. Results: `espfi_v2_results.json`. Needs xgboost, lightgbm, aeon in lstm_env and `brew install libomp`. |

## Current hardware (as of 2026-12-04)

| Board | Mesh MAC | Where | Port on the owner's Mac |
|---|---|---|---|
| ESP32 + radar (shown as ESP-02, centre) | `1A:D1:F9:37:63:F4` | laptop USB | `/dev/cu.usbserial-57460201261` |
| ESP32 | `1A:B8:15:53:56:90` | power bank | n/a |
| ESP32 (CH34x) | `1A:E3:34:0A:58:14` | power bank | n/a when on power bank |

- The ESP32-C3 (`1A:72:A1:6E:6F:28`) was removed on 2026-12-03. All three
  nodes are now classic ESP32s.
- Only the USB board's receive side is visible: 2 of the 6 directed links
  (ESP-01→ESP-02 and ESP-03→ESP-02, about 27–33 Hz each). "ON USB · NOT HEARD"
  on ESP-02 is expected. Plugging more boards into USB adds more links.
- Point the radar at the open floor, not at a bed. A sleeping person reads as
  permanent presence.
- On another machine the port names differ. Find them with
  `ls /dev/cu.usb*` and edit `.claude/launch.json`.

## How to run

### 0. One-time setup

```bash
# Python venv (not tracked)
python3 -m venv ESP32-CSI-Tool/csi_env
ESP32-CSI-Tool/csi_env/bin/pip install -r ESP32-CSI-Tool/har/requirements.txt
ESP32-CSI-Tool/csi_env/bin/pip install -r ESP32-CSI-Tool/har/dashboard/requirements.txt

# ESP-IDF v4.4 is vendored in esp-idf/; install its toolchain once
./esp-idf/install.sh esp32,esp32c3
```

On macOS with Homebrew Python 3.12, `export.sh` breaks. Put the IDF venv first
before flashing:

```bash
export PATH=$HOME/.espressif/python_env/idf4.4_py3.9_env/bin:$PATH
```

### 1. Flash (each board, one at a time)

```bash
cd ESP32-CSI-Tool
./mesh/flash.sh esp32 /dev/cu.usbserial-XXXX
```

If a board doesn't show up in `ls /dev/cu.*`, try a data cable instead of a
charge-only one, skip the hub, or hold BOOT while plugging in. The app console
runs at **460800** baud: 115200 looks like garbage.

### 2. Dashboard

```bash
# No hardware, simulated mesh, http://127.0.0.1:8002
csi_env/bin/python har/dashboard/mesh_server.py --demo --http-port 8002

# Live, http://127.0.0.1:8003
csi_env/bin/python har/dashboard/mesh_server.py --ports /dev/cu.usbserial-XXXX --nodes 3 --http-port 8003
```

In Claude Code's desktop app these are the `mesh-demo` and `mesh-live` configs
in `.claude/launch.json`. Hard-reload (or add `?v=N`) after editing `mesh.html`:
the browser caches it.

### 3. Calibrate, after any board moves (needs ~3 min of empty room)

Stop the dashboard first, then:

```bash
csi_env/bin/python har/mesh_record.py --label empty --lead-in 30 --duration 90 --ports <ports...>
csi_env/bin/python har/mesh_record.py --label empty --duration 90 --ports <ports...>
csi_env/bin/python har/mesh_calibrate.py har/recordings/mesh/<ts1>_empty.lines --check har/recordings/mesh/<ts2>_empty.lines
```

`profile.json` was recalibrated on 2026-12-04 for the three-ESP32 setup
(radar board on USB). Besides each link's empty-room baseline it now holds a
**radar baseline**: presence is decided from the radar's per-gate energy (90th
percentile over 6 s) against the empty room, not from the module's own present
flag, which dropped a seated person for a full minute. Recalibrate after any
board moves.

**Through-door layout (2026-12-05).** Laptop + ESP-02 + radar outside a closed
door, ESP-01/ESP-03 inside, ~4 m apart. Calibration:
`har/rooms/mesh/throughdoor_wifi_profile.json` (`"radar_off": true`: the radar
behind the door gave 93% false presence on an empty null check, so it is
ignored). Held-out takes: empty → NO MOTION 100% (left link over threshold 0%),
one person walking inside → MOVING 99% (left link 77%). Wi-Fi sees motion
through the door, not still people or a count.

### 4. Tests

```bash
csi_env/bin/python har/test_mesh_engine.py
csi_env/bin/python har/test_mmwave.py
csi_env/bin/python har/test_sleep_rule.py
csi_env/bin/python har/dashboard/test_dashboard.py
csi_env/bin/python har/dashboard/test_rank_dashboard.py
```

## Git

- Remotes: `origin` = Amritesh-Bhardwaj/Capstone_ESP (team repo),
  `fork` = gurnoorpannu/Capstone_ESP.
- Mesh work is on branch `mesh-three-esp32`, built on `mesh-radar-dashboard`.
- Not tracked: venvs, `recordings/`, `logs/`, build dirs, per-target
  `sdkconfig.esp32*`. Tracked: `sdkconfig.defaults*`, `profile.json`, the room1
  model.

## Open items

- The board distances in the map (1.6 m between side boards, 2.2 m from each
  side board to the radar board) are guesses. Tape-measure them and enter them
  via **Change** in the Nodes panel.
- The radar motion threshold in `mesh_engine.py` is provisional (one unlabelled
  session).
- Next phases (zones per link, LD2450 radar for positions, radar-taught Wi-Fi):
  `docs/ROADMAP.md`.

## Docs map

`docs/DATA.md` (all recordings, start here for findings), `docs/METHODS.md`,
`docs/CONTEXT.md` (single-board era state), `docs/RESULTS.md`, `docs/DEMO.md`,
`docs/ROADMAP.md`, `architecture/*.md`, `ESP32-CSI-Tool/har/README.md`.
