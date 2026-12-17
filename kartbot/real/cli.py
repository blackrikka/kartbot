"""UNTESTED against the real game: command line for the real-game adapter.

    python -m kartbot.real check
    python -m kartbot.real calibrate (--image shot.png | --grab --monitor L,T,W,H) [--no-gui ...]
    python -m kartbot.real dryrun --config c.json --driver pure_pursuit [--seconds 60]
    python -m kartbot.real run --config c.json --driver pure_pursuit --steer-only --max-seconds 20
    python -m kartbot.real replay <session_dir | png_dir> --config c.json --driver pure_pursuit
    python -m kartbot.real record --config c.json [--map village_elevated_rush] [--laps 2]

Only `run` can send keys. `record` sends NO keys: it logs the minimap and your presses of the
configured game keys plus F9 and F12 (see kartbot/real/record.py), and only after the typed "yes" (or --i-understand), a working F12
kill switch and a 3 s countdown. `dryrun` and `replay` use the dry_run backend. Screen capture
and keyboard output only. No game memory, no process access, no input injection, no
randomised or humanised input timing, no anti-cheat evasion. Automating online play likely
violates the publisher's terms of service. Offline / time-trial only, at your own risk.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from kartbot.real import calibrate as C
from kartbot.real.checks import run_checks
from kartbot.real.game_env import _make_driver, load_config
from kartbot.real.keys import DEFAULT_KEYMAP, ROLES, STEER_ONLY_ROLES, KeyController
from kartbot.real.overlay import render_overlay
from kartbot.real.perception import PerceptionConfig
from kartbot.real.record import (
    PROTOCOL_TEXT,
    PynputKeySource,
    RecordConfig,
    RecordLogger,
    build_meta,
    now_stamp,
    record_banner,
    run_record,
)
from kartbot.real.session import (
    ActionFilter,
    KillSwitch,
    ManualClock,
    MssSource,
    PngDirSource,
    SessionLogger,
    Watchdog,
    run_session,
    to_uint8_rgb,
)

BANNER = "\n".join([
    "=" * 76,
    "KARTBOT REAL-GAME ADAPTER: UNTESTED AGAINST THE REAL GAME",
    "Automating KartRider online play likely violates the publisher's terms of service",
    "and can get accounts banned. Offline / time-trial only, at your own risk.",
    "Screen capture and keyboard output only. No game memory, no process access,",
    "no input injection, no randomised input, no anti-cheat evasion.",
    "PRESS F12 AT ANY TIME TO STOP AND RELEASE ALL KEYS.",
    "=" * 76,
])
RUNS_DIR = "runs"


def _utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git_hash() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        return res.stdout.strip() or None
    except Exception:
        return None


def _versions() -> dict:
    import matplotlib
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "git": _git_hash()}


def _screen_info() -> dict:
    from kartbot.real.checks import _dpi_scale_windows, _screen_size
    size = _screen_size()
    scale = _dpi_scale_windows()
    return {"screen_size": list(size) if size else None,
            "dpi_scale": scale}


def _printer(row: dict) -> None:
    hold = row["keys_held"] or "-"
    wd = f" | WATCHDOG {row['watchdog']}" if row["watchdog"] else ""
    print(f"frame {row['frame']:6d} t {row['t']:7.2f} | speed {row['speed']:5.2f} "
          f"on_road {row['on_road']} rf {row['road_frac']:.3f} lat {row['lateral_offset']:+.3f} "
          f"hd {row['heading_error']:+.3f} | steer {row['steer']:+.2f} thr {row['throttle']:+.2f} "
          f"drift {row['drift']} boost {row['boost']} | would hold {hold} "
          f"| loop {row['loop_ms']:.1f} ms perc {row['perc_ms']:.1f} ms{wd}")


def _keys_from_config(cfg: dict, roles, *, dry: bool = False) -> KeyController:
    """KeyController from the config. dry=True forces the dry_run backend (no keys sent)."""
    keys = cfg.get("keys", {})
    backend = "dry_run" if dry else keys.get("backend", "dry_run")
    return KeyController(backend=backend, keymap=keys.get("keymap", {}),
                         pwm_window=int(keys.get("pwm_window", 3)),
                         deadband=float(keys.get("deadband", 0.2)), roles=tuple(roles))


def _load_driver(args):
    if args.driver == "learned" and args.model:
        from kartbot.drivers.policy import LearnedDriver
        return LearnedDriver.from_npz(args.model)
    return _make_driver(args.driver)


def _load_image(path: str) -> np.ndarray:
    from matplotlib.image import imread
    return to_uint8_rgb(imread(path))


# ----------------------------------------------------------------- commands
def cmd_check(args) -> int:
    return run_checks(print, listener_test=not args.no_listener)


def cmd_calibrate(args) -> int:
    if args.grab:
        if not args.monitor:
            print("--grab needs --monitor L,T,W,H")
            return 2
        if not _need_mss():
            return 2
        L, T, W, H = C.parse_xywh(args.monitor)
        img = MssSource({"left": L, "top": T, "width": W, "height": H})()
        grab_monitor = {"left": L, "top": T, "width": W, "height": H}
    elif args.image:
        img = _load_image(args.image)
        grab_monitor = None
    else:
        print("give --image shot.png or --grab --monitor L,T,W,H")
        return 2

    roi = C.parse_xywh(args.roi) if args.roi else None
    kart = C.parse_uv(args.kart) if args.kart else None
    width_px = args.width_px
    if not args.no_gui and (kart is None or width_px is None):
        try:
            picked = C.pick_interactive(img)
            roi = tuple(picked["roi"])
            kart = picked["kart"]
            width_px = picked["width_px"]
        except C.GuiUnavailable as exc:
            print(f"GUI picker unavailable: {exc}")
            if kart is None or width_px is None:
                print("pass --roi, --kart u,v (ROI crop coordinates) and --width-px to calibrate "
                      "without a GUI")
                return 2
    if kart is None:
        print("no kart position: pass --kart u,v in ROI crop coordinates")
        return 2
    icon = None
    if args.minimap_mode == "static":
        if not args.icon:
            print("static minimap: pass --icon u,v (kart icon, ROI crop coordinates)")
            return 2
        icon = C.parse_uv(args.icon)
    if width_px is None and args.known_length_px is None:
        print("no scale: pass --width-px (road width in pixels) or --known-length-px and "
              "--known-length-m")
        return 2

    hsv_lo = _parse3(args.hsv_lo)
    hsv_hi = _parse3(args.hsv_hi)
    out_prefix = Path(args.out_dir) / f"calib_{_utc_stamp()}"
    extra = None
    if grab_monitor is not None:
        x, y, w, h = roi if roi is not None else (0, 0, grab_monitor["width"], grab_monitor["height"])
        extra = {"capture": {"monitor": {"left": grab_monitor["left"] + x,
                                         "top": grab_monitor["top"] + y,
                                         "width": w, "height": h}}}
    record_section = {"minimap_mode": args.minimap_mode}
    if icon is not None:
        crop = img if roi is None else img[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
        try:
            lo, hi = C.suggest_icon_hsv(crop, icon)
        except ValueError as exc:
            print(str(exc))
            return 2
        record_section.update({"icon_hsv_lo": list(lo), "icon_hsv_hi": list(hi)})
        print(f"icon hsv suggested from a 3 px disk: lo {list(lo)} hi {list(hi)}")
    extra = {**(extra or {}), "record": record_section}
    res = C.calibrate_no_gui(img, kart_px=kart, width_px=width_px,
                             track_width_m=args.track_width_m,
                             known_length_px=args.known_length_px,
                             known_length_m=args.known_length_m, roi=roi,
                             hsv_lo=hsv_lo, hsv_hi=hsv_hi, heading_rad=args.heading_rad,
                             out_prefix=out_prefix, config_path=args.config, extra_updates=extra)
    print(json.dumps(res, indent=2))
    print(f"scale: {res['scale_note']}")
    print(f"hsv: {res['hsv_source']}")
    print(f"assumption: {res['assumption']}")
    print("Check the overlay: the road mask must match the road, and the kart marker must sit on the kart.")
    print("Then grab twice during a turn and compare: if the minimap stays north-up, this adapter cannot work.")
    return 0


def cmd_record(args) -> int:
    """Record mode. Sends NO keys: no key backend is built. The pynput listener is passive."""
    from kartbot.real.checks import _has
    if not _need_mss():
        return 2
    if not _has("pynput"):
        print("record needs pynput for F9/F12 and the game keys: pip install -e \".[real]\". "
              "Nothing was started.")
        return 2
    if args.laps is not None and args.laps < 1:
        print("--laps must be at least 1")
        return 2
    if args.note and len(args.note) > 200:
        print("--note is limited to 200 characters")
        return 2
    cfg = load_config(args.config)
    try:
        rec = RecordConfig.from_dict(cfg.get("record"))
    except ValueError as exc:
        print(f"record config: {exc}. Nothing was started.")
        return 2
    perc = PerceptionConfig.from_dict(cfg["perception"])
    keymap = dict(DEFAULT_KEYMAP)
    keymap.update(cfg.get("keys", {}).get("keymap", {}))
    print(BANNER)
    print(record_banner(keymap))
    print(PROTOCOL_TEXT)
    run_dir = Path(args.out_dir) / f"record_{now_stamp()}"
    meta = build_meta(rec=rec, perc=perc, cfg=cfg, keymap=keymap, map_name=args.map,
                      laps=args.laps, note=args.note or "", debug_frames=args.debug_frames,
                      argv=sys.argv, screen=_screen_info())
    logger = RecordLogger(run_dir, meta, debug_frames=args.debug_frames)
    source = MssSource(cfg["capture"]["monitor"])
    key_source = PynputKeySource(keymap, mark_key=rec.mark_key, stop_key=rec.stop_key,
                                 clock=time.perf_counter)
    print(f"session dir: {run_dir}; starting in {args.countdown:g} s. F9 = lap mark, F12 = stop.")
    summary = run_record(grab=source, key_source=key_source, perc=perc, rec=rec, logger=logger,
                         clock=time.perf_counter, sleep=time.sleep,
                         max_seconds=args.max_seconds, laps=args.laps,
                         countdown_s=args.countdown, debug_frames=args.debug_frames, out=print)
    loop = summary["loop"]
    if loop["n"]:
        print(f"frames {summary['n_frames']}, loop {loop['hz']:.1f} Hz, p95 {loop['p95_ms']:.1f} ms, "
              f"marks {summary['n_marks']}")
    if summary["key_events"] == 0:
        print("WARNING: 0 key events were seen. The listener may not receive keys while the "
              "game has focus (try the same privilege level as the game).")
    print(f"stopped: {summary['stop_reason']}. NO keys were sent.")
    print(f"session dir: {summary['dir']}")
    print("send meta.json, frames.csv, events.csv (zip the folder). "
          "Do NOT send debug/ unless you want to.")
    return 0


def _parse3(text: str | None):
    if text is None:
        return None
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError("expected H,S,V")
    return tuple(parts)


def _need_mss() -> bool:
    from kartbot.real.checks import _has
    if _has("mss"):
        return True
    print("screen capture needs mss: pip install -e \".[real]\" (Windows: run it in the game's "
          "Python environment). Nothing was started.")
    return False


def cmd_dryrun(args) -> int:
    if not _need_mss():
        return 2
    cfg = load_config(args.config)
    perc = PerceptionConfig.from_dict(cfg["perception"])
    loop = cfg.get("loop", {})
    keys = _keys_from_config(cfg, ROLES, dry=True)     # dryrun never sends keys
    driver = _load_driver(args)
    run_dir = Path(args.out_dir) / f"real_{_utc_stamp()}"
    meta = {"mode": "dryrun", "driver": args.driver, "model": args.model, "argv": sys.argv,
            "config": cfg, "seconds": args.seconds, "save_every": args.save_every,
            "allow_drift": args.allow_drift, **_versions(), **_screen_info()}
    logger = SessionLogger(run_dir, meta, save_every=args.save_every)
    ks = KillSwitch(str(loop.get("kill_key", "f12")))
    ks_ok = ks.start()
    print(BANNER)
    print(f"dryrun: no keys are sent. Kill switch {'running' if ks_ok else 'NOT available'}. "
          f"Session dir: {run_dir}")
    source = MssSource(cfg["capture"]["monitor"])
    summary = run_session(
        grab=source, keys=keys, driver=driver, perc=perc,
        watchdog=Watchdog.from_dict(cfg.get("watchdog")),
        action_filter=ActionFilter(no_drift=not args.allow_drift),
        logger=logger, hz=float(loop.get("hz", 20.0)), max_seconds=args.seconds,
        countdown_s=0, stop_on_watchdog=False, should_stop=lambda: ks.triggered,
        overlay_fn=render_overlay if args.save_every > 0 else None,
        on_frame=_printer, out=print)
    ks.stop()
    _print_latency(summary)
    return 0


def _print_latency(summary: dict) -> None:
    loop = summary["latency"]["loop"]
    if loop["n"]:
        print(f"latency: loop mean {loop['mean_ms']:.1f} ms, p95 {loop['p95_ms']:.1f} ms, "
              f"{loop['hz']:.1f} Hz over {loop['n']} frames")
    for w in summary["latency"]["warnings"]:
        print(f"WARNING: {w}")


def cmd_run(args) -> int:
    if not _need_mss():
        return 2
    cfg = load_config(args.config)
    perc = PerceptionConfig.from_dict(cfg["perception"])
    loop = cfg.get("loop", {})
    print(BANNER)
    if not args.i_understand:
        try:
            answer = input("Type yes to continue, anything else to abort: ")
        except EOFError:          # no terminal to answer on: treat as no
            answer = ""
        if answer.strip().lower() != "yes":
            print("aborted; no keys were sent")
            return 1
    ks = KillSwitch(str(loop.get("kill_key", "f12")))
    if not ks.start():
        print("refusing to run: pynput is not available, so the F12 kill switch cannot run. "
              "Install the real extra (pip install -e \".[real]\") or use dryrun / replay.")
        return 2
    backend = cfg.get("keys", {}).get("backend", "dry_run")
    if backend == "dry_run":
        print("WARNING: the config keys backend is dry_run, so no keys will be sent")
    roles = STEER_ONLY_ROLES if args.steer_only else ROLES
    try:
        keys = _keys_from_config(cfg, roles)
    except ImportError as exc:
        ks.stop()
        print(f"cannot open the keyboard backend: {exc}")
        return 2
    driver = _load_driver(args)
    run_dir = Path(args.out_dir) / f"real_{_utc_stamp()}"
    meta = {"mode": "run", "driver": args.driver, "model": args.model, "argv": sys.argv,
            "config": cfg, "steer_only": args.steer_only, "allow_drift": args.allow_drift,
            "max_seconds": args.max_seconds, **_versions(), **_screen_info()}
    logger = SessionLogger(run_dir, meta, save_every=args.save_every)
    countdown = int(loop.get("countdown_s", 3))
    print(f"session dir: {run_dir}; starting in {countdown} s. Press F12 to stop.")
    source = MssSource(cfg["capture"]["monitor"])
    try:
        summary = run_session(
            grab=source, keys=keys, driver=driver, perc=perc,
            watchdog=Watchdog.from_dict(cfg.get("watchdog")),
            action_filter=ActionFilter(steer_only=args.steer_only, no_drift=not args.allow_drift),
            logger=logger, hz=float(loop.get("hz", 20.0)), max_seconds=args.max_seconds,
            countdown_s=countdown, stop_on_watchdog=True, should_stop=lambda: ks.triggered,
            overlay_fn=render_overlay if args.save_every > 0 else None,
            on_frame=_printer, out=print)
    finally:
        ks.stop()
    _print_latency(summary)
    print(f"stopped: {summary['stopped_by']}; all keys released")
    return 0


def cmd_replay(args) -> int:
    cfg = load_config(args.config)
    perc = PerceptionConfig.from_dict(cfg["perception"])
    loop = cfg.get("loop", {})
    print(BANNER)
    source = PngDirSource(args.source)
    hz = float(loop.get("hz", 20.0))
    clock = ManualClock()
    keys = _keys_from_config(cfg, ROLES, dry=True)
    driver = _load_driver(args)
    run_dir = Path(args.out_dir) / f"replay_{_utc_stamp()}"
    meta = {"mode": "replay", "source": str(args.source), "frames": len(source),
            "driver": args.driver, "model": args.model, "argv": sys.argv, "config": cfg,
            **_versions()}
    logger = SessionLogger(run_dir, meta, save_every=1 if args.overlay else 0)
    summary = run_session(
        grab=source, keys=keys, driver=driver, perc=perc,
        watchdog=Watchdog.from_dict(cfg.get("watchdog")),
        action_filter=ActionFilter(no_drift=not args.allow_drift),
        logger=logger, hz=hz, max_seconds=len(source) / hz + 1.0, countdown_s=0,
        stop_on_watchdog=False, clock=clock, sleep=clock.sleep,
        overlay_fn=render_overlay if args.overlay else None, on_frame=_printer, out=print)
    _print_latency(summary)
    print(f"replay written to {run_dir}")
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m kartbot.real",
                                 description="UNTESTED real-game adapter. Read the warning first.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="environment check; sends no keys")
    p.add_argument("--no-listener", action="store_true", help="skip the 1 s F12 listener test")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("calibrate", help="suggest HSV, kart pixel and scale from a screenshot")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--image", help="PNG screenshot of the game")
    src.add_argument("--grab", action="store_true", help="grab one frame of --monitor now")
    p.add_argument("--monitor", help="L,T,W,H screen region for --grab")
    p.add_argument("--roi", help="x,y,w,h crop of the minimap in image coordinates")
    p.add_argument("--kart", help="u,v kart marker in ROI crop coordinates")
    p.add_argument("--width-px", type=float, help="road width across the track, in pixels")
    p.add_argument("--track-width-m", type=float, default=C.DEFAULT_TRACK_WIDTH_M,
                   help="road width in metres (a guess unless measured)")
    p.add_argument("--known-length-px", type=float)
    p.add_argument("--known-length-m", type=float)
    p.add_argument("--hsv-lo", help="H,S,V lower bound (overrides the suggestion)")
    p.add_argument("--hsv-hi", help="H,S,V upper bound (overrides the suggestion)")
    p.add_argument("--heading-rad", type=float, default=float(np.pi / 2),
                   help="kart heading in the frame; pi/2 = kart points up")
    p.add_argument("--minimap-mode", choices=["rotating", "static"], default="rotating",
                   help="rotating: the outline turns around the kart; static: a dot moves on a "
                        "fixed outline (needs --icon)")
    p.add_argument("--icon", help="u,v kart icon in ROI crop coordinates (static mode)")
    p.add_argument("--config", help="merge the result into this config (backup written first)")
    p.add_argument("--out-dir", default="calib")
    p.add_argument("--no-gui", action="store_true", help="never open the interactive picker")
    p.set_defaults(func=cmd_calibrate)

    for name, fn, helptext in (
            ("dryrun", cmd_dryrun, "live capture, dry_run keys: prints what it would press"),
            ("run", cmd_run, "LIVE: sends keys after the warning, a 'yes' and the kill switch")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--config", required=True)
        p.add_argument("--driver", choices=["pure_pursuit", "learned"], default="pure_pursuit")
        p.add_argument("--model", help="learned driver weights (.npz); default models/es_policy.npz")
        p.add_argument("--out-dir", default=RUNS_DIR)
        p.add_argument("--save-every", type=int, default=5,
                       help="save raw and overlay PNGs every N frames (0 = none)")
        p.add_argument("--allow-drift", action="store_true",
                       help="let the driver press drift and boost (default: forced off)")
        p.add_argument("--no-drift", action="store_true",
                       help="explicit form of the default: drift and boost forced off")
        if name == "dryrun":
            p.add_argument("--seconds", type=float, default=60.0)
        else:
            p.add_argument("--steer-only", action="store_true",
                           help="you hold Up and drift by hand; only steering is sent")
            p.add_argument("--max-seconds", type=float, default=60.0)
            p.add_argument("--i-understand", action="store_true",
                           help="skip the typed 'yes' prompt")
        p.set_defaults(func=fn)

    p = sub.add_parser("record", help="you drive; sends NO keys; logs minimap and your presses")
    p.add_argument("--config", required=True)
    p.add_argument("--map", default="village_elevated_rush", help="map name (recorded in meta)")
    p.add_argument("--laps", type=int, help="auto-stop 2 s after the (laps+1)-th F9 mark")
    p.add_argument("--max-seconds", type=float, default=300.0)
    p.add_argument("--countdown", type=float, default=3.0, help="seconds before logging starts")
    p.add_argument("--note", help="free text, <= 200 characters")
    p.add_argument("--debug-frames", type=int, default=0,
                   help="save the first N minimap frames, downscaled to <= 160 px (default 0)")
    p.add_argument("--out-dir", default=RUNS_DIR)
    p.set_defaults(func=cmd_record)

    # dispatched in main() before parsing: `fit` forwards its own arguments to kartbot.calib.fit
    sub.add_parser("fit", help="offline: calibration report from record logs (numbers only)")

    p = sub.add_parser("replay", help="offline: replay PNG frames through the same loop")
    p.add_argument("source", help="a directory of PNG frames, or a session dir (uses raw/)")
    p.add_argument("--config", required=True)
    p.add_argument("--driver", choices=["pure_pursuit", "learned"], default="pure_pursuit")
    p.add_argument("--model")
    p.add_argument("--out-dir", default=RUNS_DIR)
    p.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True,
                   help="write overlay PNGs (default on)")
    p.add_argument("--allow-drift", action="store_true")
    p.set_defaults(func=cmd_replay)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "fit":
        from kartbot.calib.fit import main as fit_main
        try:
            return int(fit_main(argv[1:]))
        except KeyboardInterrupt:
            print("interrupted")
            return 130
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted; all keys released")
        return 130
