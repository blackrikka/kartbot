# kartbot-real: in-game test toolkit plan

Goal: a safe, well-instrumented, user-runnable test program for the REAL PC KartRider on the user's Windows PC, dry-run first. We cannot run the game or Windows here. Everything is UNTESTED against the real game and must say so.

## Hard constraints (keep and restate in README and CLI banner)
- Screen capture + OS keyboard input only. NO game memory reading, process access/injection, NO input randomisation/humanisation, NO anti-cheat/detection evasion.
- F12 kill switch mandatory in live mode; keys released on exit (`finally`/atexit).
- Prominent warning: automating online play likely violates the publisher's ToS and can get accounts banned; offline / time-trial only; user's own risk.
- Only the legacy (non-tech) drivers can be used: the technique physics needs drift gauge / technique / boost state that the screen does not give.

## Defects in the current adapter to fix (found by reading the code)
1. Kart marker blinds perception: `obs_from_frame` starts every march at `kart_px`, where the real minimap kart icon sits and is not road-coloured, so origin reads off-road and rays, centreline, lateral all come back 0. Fix: `kart_marker_radius_px` in `PerceptionConfig`; treat a disk around `kart_px` as road; also mask the disk out of the `estimate_shift` speed estimate (static icon pulls shift toward 0).
2. An off-road kart looks centred: `lateral_offset=(R-L)/(R+L)` stays in [-1,1] and is 0 off-road. Watchdog needs its own signals: `on_road = mask[kart_px ring]` and `road_frac` (share of road pixels in ROI).
3. `pydirectinput.PAUSE` defaults to 0.1 s per call, which alone makes 20 Hz impossible: set `PAUSE=0`, `FAILSAFE=False` in `_PyDirectInput.__init__`.
4. Steer-only mode needs key roles: `release_all` releases every keymap key and would cancel an Up key the user holds by hand. `KeyController` needs a `roles` subset.
5. Drift and boost are blind: pure pursuit presses drift on guesses and never boosts (`drift_charge` always 0). Default `--no-drift` forcing drift and boost False.

## CLI: `python -m kartbot.real <cmd>`
- `check`: OS, Python version, whether mss / pynput / pydirectinput import; screen size via mss; Windows DPI scale via ctypes (warn if not 100%); 1-second F12 listener self-test; advice (windowed/borderless 1280x720, fixed minimap size, offline time attack). Exit code 0/1. Never sends keys.
- `calibrate --image shot.png | --grab [--monitor L,T,W,H]`: ROI picker (matplotlib RectangleSelector, then click kart pixel, then two clicks across road width); with `--no-gui` or no display fall back to `--roi`, `--kart`, `--width-px`. HSV range suggested from a patch just ahead of the kart (5th-95th percentile +- margin), override with `--hsv-lo/--hi`. `px_per_m = width_px / --track-width-m` (default 12 m, labelled a guess); alternative `--known-length-px/--known-length-m`. Output `<out>_overlay.png` (4 panels: crop with ROI and kart; road mask; ray fan + centreline points; text box with Observation values, on_road, road_frac) and merges the result into `--config` after writing a timestamped backup. States the main assumption: minimap rotates and kart points up (`kart_heading_rad=pi/2`); tells the user to grab twice during a turn and compare; if the map stays north-up this adapter cannot work (README says so).
- `dryrun --config c.json --driver ... [--seconds 60] [--save-every 5]`: live capture with the `dry_run` backend. One line per frame: obs, action, keys it WOULD press. Writes a session dir. Reports loop and perception latency (mean, p95). Warns if loop < 18 Hz or p95 > 75 ms.
- `run --config c.json --driver pure_pursuit|learned [--model p.npz] [--steer-only] [--no-drift] [--max-seconds 60]`: prints the warning, user must type `yes` (unless `--i-understand`), requires working kill switch, 3 s countdown. Watchdog: no road for N frames (default 10) -> release all keys and stop; stuck (speed < 0.5 m/s for 4 s after first 5 s) -> stop; stops at max duration, F12, Ctrl+C. Every exit through `finally: keys.close()`.
- `replay <session_dir|png_dir> --config ... --driver ...`: offline; PNG directory as frame source, fake clock at 1/hz, dry-run backend; writes new CSV and overlays. Testable here.
Graceful degradation: when `on_road` False or `road_frac < min_road_frac` the action becomes `Action()` (all released); after N such frames dryrun only logs, run stops.

## Logging: `runs/real_<UTC>/`
- `meta.json`: mode, driver, model, CLI args, full config, versions, git hash, screen/DPI info, stop reason, latency stats.
- `frames.csv` columns: `frame,t,dt,loop_ms,perc_ms,on_road,road_frac,speed,heading_error,lateral_offset,ray0..ray8 (m),ax0..ax4,ay0..ay4,steer,throttle,drift,boost,keys_held,keys_down,keys_up,watchdog`.
- `raw/f_000123.png` every `--save-every` frames (for replay/recalibration); `overlay/f_000123.png` same frames annotated. No mp4 (no ffmpeg dependency).

## Files
New: `kartbot/real/__main__.py`, `cli.py`, `checks.py`, `calibrate.py` (suggest_hsv, px_per_m_from_width, pick_interactive, merge_config), `overlay.py` (render_overlay(frame, cfg, mask, obs, action, keys) -> ndarray, Agg), `session.py` (PngDirSource, Watchdog, SessionLogger, ActionFilter for steer_only/no_drift, run_session(env, driver, mode, ...) -> summary), `run_kartbot.bat`, `tests/test_real_cli.py`.
Changed: `perception.py` (marker radius, on_road, road_frac, PerceptionConfig.to_dict); `game_env.py` (step info gains on_road, road_frac, perc_ms; old `main` stays as legacy alias); `keys.py` (roles, pydirectinput PAUSE=0); `config_example.json` (kart_marker_radius_px, watchdog{}, min_road_frac); `README.md`.

## Tasks (Haiku, in order; PY=/tmp/claude-0/s/589772771701/scratchpad/venv/bin/python; do NOT start heavy jobs, a training run is using the CPU)
1. Perception: marker disk, on_road, road_frac, to_dict. Test: synthetic oval frame with a red 4 px icon at kart_px gives non-zero rays.
2. Keys: roles, pydirectinput PAUSE=0. Tests: in steer-only, release_all never touches "up"; existing key tests still pass.
3. session.py: ActionFilter, Watchdog, SessionLogger, PngDirSource, run_session. Tests: fake no-road capture stops the session within N frames with all keys released; CSV header matches schema.
4. overlay.py and calibrate.py (non-GUI path). Test: calibrate a synthetic oval PNG with `--no-gui`: writes overlay and config, suggested HSV yields mask IoU > 0.9.
5. cli.py and __main__. Smoke tests: `--help`, `check` (exit 0 or 1, must not crash without deps), `replay` on 5 synthetic PNGs.
6. Test that no subprocess in the suite uses a live backend: patch `_make_backend` so any non-dry backend raises.
7. Docs + helper: `run_kartbot.bat` menu (check / calibrate / dryrun / run steer-only); Windows install steps (`pip install -e ".[real]"`); first-test checklist (1 check; 2 calibrate from screenshot; 3 dryrun 60 s while the user drives; 4 replay; 5 `run --steer-only --no-drift --max-seconds 20` with the user holding Up; 6 only then full run); troubleshooting table (all-zero rays, wrong HSV, DPI offset, slow loop, keys ignored); what to send back (meta.json, frames.csv, 10 raw + overlay PNGs); an "UNVERIFIED" list (minimap colours/layout, rotation convention, phase-correlation speed (rotation not modelled), drift charge and boost not visible, key timing and PWM at real frame rates, pydirectinput arrow keys (extended scancodes, NumLock)). Acceptance: `grep -n "ToS" README.md`.

## Risks
Minimap may be north-up or semi-transparent over the 3D scene (breaks rotation assumption and HSV stability). Pure numpy perception (centreline tracer ~40 marches) at 300x300 may not hold 20 Hz on a slow PC: dryrun measures it. Speed estimate noisy; pure pursuit throttle/drift depend on it. pydirectinput/pynput events may be ignored by the game. DPI scaling can offset mss coordinates.
