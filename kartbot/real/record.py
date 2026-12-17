"""UNTESTED against the real game. Record mode: you drive, this program only observes.

Captures the minimap, tracks the kart pose from the minimap and writes numbers to frames.csv and
events.csv. It also passively notes YOUR presses of the configured game keys (plus F9 lap mark and
F12 stop). record mode sends NO keys: there is no key backend, no KeyController and no pynput
Controller in this module. The pynput listener is a passive listener that keeps only the game
keys and F9 / F12, drops every other key inside its callback, and never suppresses input.

Terms of service: automating or observing online KartRider play likely violates the publisher's
terms of service and can get accounts banned. Offline / time-trial only, at your own risk.
UNTESTED against the real game.

Not implemented, and never to be added: reading game memory, process access or injection, input
randomisation or humanisation, anti-cheat or detection evasion. Logs hold numbers only; debug
frames are opt-in and downscaled.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import platform
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from kartbot.real.egomotion import EgoConfig, EgoTracker, IconTracker
from kartbot.real.keys import DEFAULT_KEYMAP
from kartbot.real.perception import (
    PerceptionConfig,
    frame_signals,
    lateral_from_mask,
    mask_without_marker,
    road_mask_from_rgb,
    with_marker_as_road,
)
from kartbot.real.session import latency_stats, to_uint8_rgb

RECORD_FORMAT = "kartbot-record/1"
RECORD_COLUMNS = (
    "frame", "t", "dt", "grab_ms", "proc_ms", "dup", "on_road", "road_frac", "conf", "valid",
    "kf", "x_px", "y_px", "psi_rad", "u_px", "v_px", "width_px", "lat_px",
    "k_up", "k_down", "k_left", "k_right", "k_drift", "k_boost",
)
EVENT_COLUMNS = ("t", "kind", "name", "op")
KEY_ROLES = ("up", "down", "left", "right", "drift", "boost")
MINIMAP_MODES = ("rotating", "static")
STOP_REASONS = ("f12", "max_seconds", "laps", "keyboard_interrupt", "source_end", "error")
DEFAULT_MAX_SECONDS = 300.0
LAPS_STOP_DELAY_S = 2.0
LATERAL_MAX_PX = 150.0          # lateral search range in minimap px (px_per_m is 1.0 here)
DEBUG_MAX_SIDE_PX = 160
TIME_DECIMALS = 4
ANGLE_DECIMALS = 5

ToS_WARNING = (
    "ToS WARNING: automating or observing online KartRider play likely violates the publisher's "
    "terms of service and can get accounts banned. Offline / time-trial only, at your own risk. "
    "UNTESTED against the real game."
)
DISCLAIMER = ("UNTESTED against the real game. Record mode sends no keys. "
              "Only configured game keys + F9/F12 were recorded.")

PROTOCOL_TEXT = "\n".join([
    "CALIBRATION PROTOCOL (offline time attack, windowed or borderless, same resolution):",
    "  1. Run: record --laps 2 --map village_elevated_rush",
    "  2. Press F9 exactly at GO. Launch holding Up only, no start boost, no steering, to the first corner.",
    "  3. On the longest straight hold Up only for 3 s or more: no boost, drift or steering.",
    "  4. In at least 3 corners hold one arrow fully and steadily for 1 s or more, no drift.",
    "  5. Do 5 or more drifts (drift key held >= 0.5 s) and, when the gauge is full, 2 or more",
    "     boosts on a straight with no drift or steering around them.",
    "  6. Press F9 each time you cross the finish line. After the last lap press F12.",
    "  7. Write down the official lap times from the result screen (for --official-times).",
    "  8. Several shorter sessions are fine.",
])


def record_banner(keymap: dict) -> str:
    names = ", ".join(f"{k}={keymap.get(k, DEFAULT_KEYMAP.get(k, '?'))}" for k in KEY_ROLES)
    return "\n".join([
        "=" * 76,
        "RECORD MODE: this program sends NO keys. It reads the minimap and notes when YOU press",
        f"the game keys <{names}> plus F9 and F12, only until you stop. No other key is recorded.",
        ToS_WARNING,
        "No game memory, no process access, no input injection, no randomised input.",
        "F9 = lap mark (press at GO and at each finish-line crossing). F12 = stop.",
        "=" * 76,
    ])


# ----------------------------------------------------------------- config
@dataclass(frozen=True)
class RecordConfig:
    minimap_mode: str = "rotating"
    hz: float = 20.0
    mark_key: str = "f9"
    stop_key: str = "f12"
    ego_downsample: int = 2
    rot_search_deg: float = 6.0
    rot_step_deg: float = 1.0
    keyframe_max_rot_deg: float = 10.0
    keyframe_max_shift_frac: float = 0.2
    min_conf: float = 0.3
    icon_hsv_lo: tuple | None = None
    icon_hsv_hi: tuple | None = None
    icon_min_px: int = 4

    @classmethod
    def from_dict(cls, d: dict | None) -> "RecordConfig":
        d = {k: v for k, v in (d or {}).items() if not k.startswith("_")}
        lo = d.get("icon_hsv_lo")
        hi = d.get("icon_hsv_hi")
        cfg = cls(
            minimap_mode=str(d.get("minimap_mode", "rotating")),
            hz=float(d.get("hz", 20.0)),
            mark_key=str(d.get("mark_key", "f9")).lower(),
            stop_key=str(d.get("stop_key", "f12")).lower(),
            ego_downsample=int(d.get("ego_downsample", 2)),
            rot_search_deg=float(d.get("rot_search_deg", 6.0)),
            rot_step_deg=float(d.get("rot_step_deg", 1.0)),
            keyframe_max_rot_deg=float(d.get("keyframe_max_rot_deg", 10.0)),
            keyframe_max_shift_frac=float(d.get("keyframe_max_shift_frac", 0.2)),
            min_conf=float(d.get("min_conf", 0.3)),
            icon_hsv_lo=None if lo is None else tuple(float(x) for x in lo),
            icon_hsv_hi=None if hi is None else tuple(float(x) for x in hi),
            icon_min_px=int(d.get("icon_min_px", 4)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.minimap_mode not in MINIMAP_MODES:
            raise ValueError(f"minimap_mode must be one of {MINIMAP_MODES}")
        if self.minimap_mode == "static" and (self.icon_hsv_lo is None or self.icon_hsv_hi is None):
            raise ValueError("static minimap mode needs icon_hsv_lo and icon_hsv_hi "
                             "(run: calibrate --minimap-mode static --icon u,v)")
        if self.hz <= 0:
            raise ValueError("hz must be positive")
        if self.mark_key == self.stop_key:
            raise ValueError("mark_key and stop_key must differ")

    def ego_config(self) -> EgoConfig:
        return EgoConfig(ego_downsample=self.ego_downsample, rot_search_deg=self.rot_search_deg,
                         rot_step_deg=self.rot_step_deg,
                         keyframe_max_rot_deg=self.keyframe_max_rot_deg,
                         keyframe_max_shift_frac=self.keyframe_max_shift_frac,
                         min_conf=self.min_conf)

    def to_dict(self) -> dict:
        return {"minimap_mode": self.minimap_mode, "hz": self.hz, "mark_key": self.mark_key,
                "stop_key": self.stop_key, "ego_downsample": self.ego_downsample,
                "rot_search_deg": self.rot_search_deg, "rot_step_deg": self.rot_step_deg,
                "keyframe_max_rot_deg": self.keyframe_max_rot_deg,
                "keyframe_max_shift_frac": self.keyframe_max_shift_frac,
                "min_conf": self.min_conf,
                "icon_hsv_lo": None if self.icon_hsv_lo is None else list(self.icon_hsv_lo),
                "icon_hsv_hi": None if self.icon_hsv_hi is None else list(self.icon_hsv_hi),
                "icon_min_px": self.icon_min_px}


# ------------------------------------------------------------- key mapping
_ALIASES = {"shift_l": "shift", "shift_r": "shift", "ctrl_l": "ctrl", "ctrl_r": "ctrl"}


def _key_norm(name: str) -> str:
    n = str(name).strip().lower()
    if n.startswith("key."):
        n = n[4:]
    return _ALIASES.get(n, n)


def role_of(key_repr: str, keymap: dict) -> str | None:
    """Game role for a key name, or None. Only the configured game keys have a role.

    keymap maps role -> key name (e.g. {"drift": "shift"}). shift_l / shift_r count as shift and
    ctrl_l / ctrl_r as ctrl. Any other key returns None and is not recorded.
    """
    n = _key_norm(key_repr)
    for role in KEY_ROLES:
        target = keymap.get(role, DEFAULT_KEYMAP.get(role))
        if target is not None and _key_norm(target) == n:
            return role
    return None


# ---------------------------------------------------------------- key sources
Event = tuple  # (t_abs, kind, name, op)


class ScriptedKeySource:
    """Replays a fixed list of (t_abs, kind, name, op) events. Used by the tests and the synthetic
    renderer. Times are clock readings, not relative to t0."""

    def __init__(self, events=()):
        self._events = sorted((tuple(e) for e in events), key=lambda e: e[0])
        self._i = 0

    def start(self) -> bool:
        return True

    def drain(self, until_abs: float) -> list:
        out = []
        while self._i < len(self._events) and self._events[self._i][0] <= until_abs:
            out.append(self._events[self._i])
            self._i += 1
        return out

    def stop(self) -> None:
        pass


class PynputKeySource:
    """Passive pynput listener. Lazy import inside start(). Keeps only the configured game keys
    (as roles) plus the mark and stop keys. Every other key is dropped inside the callback and is
    never stored or counted. Never suppresses."""

    def __init__(self, keymap: dict, *, mark_key: str = "f9", stop_key: str = "f12",
                 clock: Callable[[], float] = time.perf_counter):
        # clock must be the same clock run_record uses, so event times line up with frames.
        self.keymap = dict(keymap)
        self.mark_key = mark_key
        self.stop_key = stop_key
        self.clock = clock
        self._queue: deque = deque()
        self._listener = None

    @staticmethod
    def key_name(key) -> str | None:
        ch = getattr(key, "char", None)
        if ch:
            return str(ch).lower()
        name = str(key)
        return _key_norm(name)

    def _on_event(self, key, pressed: bool) -> None:
        name = self.key_name(key)
        if name is None:
            return
        t = self.clock()
        if pressed and name == self.mark_key:
            self._queue.append((t, "mark", "lap", ""))
            return
        if pressed and name == self.stop_key:
            self._queue.append((t, "stop", "f12", ""))
            return
        role = role_of(name, self.keymap)
        if role is None:
            return                      # dropped inside the callback: not stored, not counted
        self._queue.append((t, "key", role, "down" if pressed else "up"))

    def start(self) -> bool:
        try:
            from pynput import keyboard  # lazy, optional
        except ImportError:
            return False
        self._listener = keyboard.Listener(
            on_press=lambda k: self._on_event(k, True),
            on_release=lambda k: self._on_event(k, False))
        self._listener.daemon = True
        self._listener.start()
        return True

    def drain(self, until_abs: float) -> list:
        out = []
        while self._queue and self._queue[0][0] <= until_abs:
            out.append(self._queue.popleft())
        return out

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


# ---------------------------------------------------------------- formatting
def _fmt(value, decimals: int) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    v = float(value)
    if not math.isfinite(v):
        return ""
    return f"{v:.{decimals}f}"


def _canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _git_hash() -> str | None:
    try:
        root = Path(__file__).resolve().parents[2]
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        return res.stdout.strip() or None
    except Exception:
        return None


# -------------------------------------------------------------------- logger
class RecordLogger:
    """Writes runs/record_<UTC>/: meta.json (rewritten at close), frames.csv and events.csv
    (streamed), and debug/*.png only when debug_frames > 0."""

    def __init__(self, out_dir: str | Path, meta: dict, *, debug_frames: int = 0):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.debug_frames = int(debug_frames)
        if self.debug_frames > 0:
            (self.dir / "debug").mkdir(exist_ok=True)
        self.meta = dict(meta)
        self.meta["status"] = "running"
        self._write_meta()
        self._fh_frames = open(self.dir / "frames.csv", "w", newline="", encoding="utf-8")
        self._fh_frames.write(",".join(RECORD_COLUMNS) + "\n")
        self._fh_events = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self._fh_events.write(",".join(EVENT_COLUMNS) + "\n")
        self.n_frames = 0
        self.n_events = 0
        self.n_marks = 0
        self.n_key_events = 0
        self._closed = False

    def log_frame(self, row: dict) -> None:
        extra = set(row) - set(RECORD_COLUMNS)
        if extra:
            raise KeyError(f"unknown frame columns: {sorted(extra)}")
        angles = {"psi_rad"}
        cells = []
        for c in RECORD_COLUMNS:
            v = row[c]
            if c in ("frame", "dup", "on_road", "valid", "kf") or c.startswith("k_"):
                cells.append(_fmt(v, 0))
            elif c in angles:
                cells.append(_fmt(v, ANGLE_DECIMALS))
            else:
                cells.append(_fmt(v, TIME_DECIMALS))
        self._fh_frames.write(",".join(cells) + "\n")
        self.n_frames += 1

    def log_event(self, t: float, kind: str, name: str, op: str = "") -> None:
        self._fh_events.write(",".join([_fmt(t, TIME_DECIMALS), kind, name, op or ""]) + "\n")
        self.n_events += 1
        if kind == "mark":
            self.n_marks += 1
        if kind == "key":
            self.n_key_events += 1

    def save_debug(self, index: int, rgb: np.ndarray) -> None:
        from matplotlib.image import imsave
        h, w = rgb.shape[:2]
        step = max(1, int(math.ceil(max(h, w) / DEBUG_MAX_SIDE_PX)))
        small = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::step, ::step, :3])
        imsave(self.dir / "debug" / f"f_{index:06d}.png", small)

    def close(self, stop_reason: str, extra: dict | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._fh_frames.close()
        self._fh_events.close()
        self.meta["status"] = "finished"
        self.meta["stop_reason"] = stop_reason
        self.meta["ended_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.meta["n_frames"] = self.n_frames
        self.meta["n_events"] = self.n_events
        self.meta["n_marks"] = self.n_marks
        self.meta["n_key_events"] = self.n_key_events
        if extra:
            self.meta.update(extra)
        self._write_meta()

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str),
                                            encoding="utf-8")


def build_meta(*, rec: RecordConfig, perc: PerceptionConfig, cfg: dict, keymap: dict, map_name: str,
               laps: int | None, note: str, debug_frames: int, argv: list[str],
               screen: dict | None = None) -> dict:
    """meta.json content known at start. Contains no hostname or user name. argv is redacted."""
    home = str(Path.home())
    clean_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    roles = {r: str(keymap.get(r, DEFAULT_KEYMAP.get(r))) for r in KEY_ROLES}
    return {
        "format": RECORD_FORMAT,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "map": map_name,
        "laps_expected": laps,
        "note": (note or "")[:200],
        "minimap_mode": rec.minimap_mode,
        "hz_target": rec.hz,
        "config": clean_cfg,
        "config_sha256": _canonical_sha256(clean_cfg),
        "perception": perc.to_dict(),
        "record": rec.to_dict(),
        "roles": roles,
        "columns": list(RECORD_COLUMNS),
        "event_columns": list(EVENT_COLUMNS),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "os": f"{platform.system()} {platform.uname().release}", "git": _git_hash()},
        "screen": screen or {},
        "argv": [str(a).replace(home, "~") for a in argv],
        "debug_frames": int(debug_frames),
        "disclaimer": DISCLAIMER,
    }


# ---------------------------------------------------------------------- loop
def run_record(*, grab: Callable[[], np.ndarray | None], key_source, perc: PerceptionConfig,
               rec: RecordConfig, logger: RecordLogger, clock: Callable[[], float] = time.perf_counter,
               sleep: Callable[[float], None] = time.sleep,
               should_stop: Callable[[], str | None] = lambda: None,
               max_seconds: float = DEFAULT_MAX_SECONDS, laps: int | None = None,
               countdown_s: float = 0.0, debug_frames: int = 0,
               out: Callable[[str], None] = print) -> dict:
    """Capture, track, log. Sends no keys: key_source only reports the user's presses.

    t0 is the clock reading when the first frame finishes capturing; every logged t is
    clock() - t0. Key and mark events are drained up to each frame's capture time, so the
    k_* columns hold the roles held at capture time. A stop request (F12, max_seconds, laps)
    takes effect at the next frame boundary. Every exit writes the stop reason and an
    events.csv "stop" row, and the finally block stops the key source.
    """
    if laps is not None and laps < 1:
        raise ValueError("laps must be >= 1")
    if countdown_s > 0:
        out(f"starting in {countdown_s:g} s ...")
        sleep(countdown_s)
    if not key_source.start():
        logger.close("error", extra={"error": "key source did not start (pynput missing?)"})
        raise RuntimeError("key source did not start (pynput missing?); nothing was recorded")

    ego = EgoTracker(perc.kart_px, rec.ego_config()) if rec.minimap_mode == "rotating" else None
    icon = None
    if rec.minimap_mode == "static":
        icon = IconTracker(rec.icon_hsv_lo, rec.icon_hsv_hi, min_px=rec.icon_min_px)
    period = 1.0 / rec.hz
    held: set[str] = set()
    stop_logged = False
    t0 = None
    prev_t = None
    prev_mask = None
    n_marks = 0
    stop_at = None
    stop_reason = None
    loop_ms: list[float] = []
    proc_ms: list[float] = []
    frame_idx = 0
    lateral_origin = np.asarray(perc.kart_px, dtype=float)

    def apply_events(until_abs: float) -> None:
        nonlocal n_marks, stop_at, stop_reason, stop_logged
        for (t_abs, kind, name, op) in key_source.drain(until_abs):
            if t0 is None or t_abs < t0:
                continue                                   # before t0: not part of the log
            t_rel = round(t_abs - t0, TIME_DECIMALS)
            if kind == "key":
                if op == "down":
                    if name in held:                       # auto-repeat press: logged once
                        continue
                    held.add(name)
                else:
                    if name not in held:
                        continue
                    held.discard(name)
                logger.log_event(t_rel, "key", name, op)
            elif kind == "mark":
                logger.log_event(t_rel, "mark", "lap", "")
                n_marks += 1
                if laps is not None and n_marks == laps + 1 and stop_at is None:
                    stop_at = t_abs + LAPS_STOP_DELAY_S
            elif kind == "stop":
                if stop_reason is None:
                    stop_reason = "f12"
                    stop_logged = True
                    logger.log_event(t_rel, "stop", "f12", "")

    try:
        while True:
            loop_t0 = clock()
            reason = should_stop()
            if reason:
                if reason not in STOP_REASONS:
                    raise ValueError(f"unknown stop reason {reason!r}")
                stop_reason = reason
                break
            g0 = clock()
            img = grab()
            grab_ms = (clock() - g0) * 1000.0
            if img is None:
                stop_reason = "source_end"
                break
            t_cap = clock()
            if t0 is None:
                t0 = t_cap
            rgb = to_uint8_rgb(img)
            p0 = time.perf_counter()
            mask = road_mask_from_rgb(rgb, perc.hsv_road_lo, perc.hsv_road_hi)
            on_road, road_frac = frame_signals(mask, perc)
            dup = prev_mask is not None and np.array_equal(mask, prev_mask)
            prev_mask = mask
            road = with_marker_as_road(mask, perc)
            if ego is not None:
                st = ego.update(mask_without_marker(mask, perc))
                x_px, y_px, psi = st.x, st.y, st.psi
                conf, valid, kf = st.conf, st.valid, st.kf
                u_px = v_px = float("nan")
            else:
                u, v, conf_i, _, valid_i = icon.update(rgb)
                x_px, y_px = u, (-v if valid_i else float("nan"))
                u_px, v_px = u, v
                psi = float("nan")
                conf = conf_i
                valid = bool(valid_i and conf_i >= rec.min_conf)
                kf = -1
            if on_road:
                l_m, r_m = lateral_from_mask(road, lateral_origin, perc.kart_heading_rad, 1.0,
                                             max_m=LATERAL_MAX_PX)
                width_px = l_m + r_m
                lat_px = (r_m - l_m) / 2.0 if width_px > 0 else float("nan")
            else:
                width_px = lat_px = float("nan")
            proc = (time.perf_counter() - p0) * 1000.0
            proc_ms.append(proc)

            t_rel = round(t_cap - t0, TIME_DECIMALS)
            dt = round(t_rel - prev_t, TIME_DECIMALS) if prev_t is not None else round(period, TIME_DECIMALS)
            prev_t = t_rel
            apply_events(t_cap)
            row = {
                "frame": frame_idx, "t": t_rel, "dt": dt, "grab_ms": grab_ms, "proc_ms": proc,
                "dup": int(dup), "on_road": int(on_road), "road_frac": road_frac, "conf": conf,
                "valid": int(bool(valid)), "kf": kf, "x_px": x_px, "y_px": y_px, "psi_rad": psi,
                "u_px": u_px, "v_px": v_px, "width_px": width_px, "lat_px": lat_px,
                "k_up": int("up" in held), "k_down": int("down" in held),
                "k_left": int("left" in held), "k_right": int("right" in held),
                "k_drift": int("drift" in held), "k_boost": int("boost" in held),
            }
            logger.log_frame(row)
            if debug_frames > 0 and frame_idx < debug_frames:
                logger.save_debug(frame_idx, rgb)
            frame_idx += 1
            if stop_reason is not None:
                break
            if stop_at is not None and clock() >= stop_at:
                stop_reason = "laps"
                break
            if t_rel >= max_seconds:
                stop_reason = "max_seconds"
                break
            elapsed = clock() - t_cap
            if elapsed < period:
                sleep(period - elapsed)
            loop_ms.append((clock() - loop_t0) * 1000.0)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    except Exception:
        stop_reason = "error"
        raise
    finally:
        try:
            if t0 is not None:
                apply_events(float("inf"))
        finally:
            key_source.stop()
            if stop_reason is None:
                stop_reason = "error"
            if t0 is not None and not stop_logged:
                logger.log_event(round(clock() - t0, TIME_DECIMALS), "stop", stop_reason, "")
            logger.close(stop_reason, extra={
                "latency": {"loop": latency_stats(loop_ms), "processing": latency_stats(proc_ms),
                            "warnings": _latency_warnings(loop_ms, proc_ms)},
                "key_events_seen": logger.n_key_events,
            })
    return {"stop_reason": stop_reason, "n_frames": logger.n_frames, "n_events": logger.n_events,
            "n_marks": logger.n_marks, "key_events": logger.n_key_events,
            "loop": latency_stats(loop_ms), "processing": latency_stats(proc_ms),
            "dir": str(logger.dir)}


def _latency_warnings(loop_ms: list[float], proc_ms: list[float]) -> list[str]:
    out = []
    stats = latency_stats(loop_ms)
    if stats["hz"] is not None and stats["hz"] < 15.0:
        out.append(f"loop runs at {stats['hz']:.1f} Hz, below 15 Hz: try ego_downsample 3")
    return out


def now_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
