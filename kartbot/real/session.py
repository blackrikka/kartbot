"""UNTESTED against the real game: session loop, watchdog, action filter and logging.

One session = one run of the perception -> driver -> keys loop over a frame source. The frame
source is a callable returning an RGB frame, or None at the end. Three sources are used:
  MssSource      live screen capture (lazy import of mss; the [real] extra)
  PngDirSource   a directory of PNG frames (replay of a dry run or of saved raw frames)
  any callable   tests pass a fake source

Nothing here reads game memory, touches the game process, or injects input. Keys go only
through the KeyController the caller passes in. The loop always ends in a finally block that
releases every key. See README.md "Real game warning".
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from kartbot.real.keys import KeyController
from kartbot.real.perception import (
    PerceptionConfig,
    estimate_shift,
    frame_signals,
    mask_without_marker,
    obs_from_frame,
    road_mask_from_rgb,
)
from kartbot.types import N_RAYS, RAY_MAX, Action, Driver

FRAME_COLUMNS = (
    ["frame", "t", "dt", "loop_ms", "perc_ms", "on_road", "road_frac", "speed",
     "heading_error", "lateral_offset"]
    + [f"ray{i}" for i in range(N_RAYS)]
    + [f"ax{i}" for i in range(5)]
    + [f"ay{i}" for i in range(5)]
    + ["steer", "throttle", "drift", "boost", "keys_held", "keys_down", "keys_up", "watchdog"]
)
TARGET_HZ_WARN = 18.0
LATENCY_P95_WARN_MS = 75.0


# ------------------------------------------------------------------ clocks
class ManualClock:
    """Fake clock for replay and tests: sleep() advances time, nothing else does."""

    def __init__(self, t0: float = 0.0):
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))


# ------------------------------------------------------------ action filter
@dataclass(frozen=True)
class ActionFilter:
    """Turns the driver's action into the action that may be sent.

    steer_only: the user holds Up (and drift/boost) by hand. Only steering is sent, and the
                KeyController must be built with roles STEER_ONLY_ROLES as well.
    no_drift:   drift and boost are forced off. The adapter cannot see the drift charge, so
                the pure-pursuit drift and boost decisions are guesses (defect 5 in the plan).
    """
    steer_only: bool = False
    no_drift: bool = True

    def __call__(self, a: Action) -> Action:
        if self.steer_only:
            return Action(steer=a.steer, throttle=0.0, drift=False, boost=False)
        if self.no_drift:
            return replace(a, drift=False, boost=False)
        return a


# ----------------------------------------------------------------- watchdog
@dataclass
class Watchdog:
    """Stops a session when the screen stops looking like a road or the kart stops moving.

    no_road: the frame is not on road (or road_frac is below min_road_frac) for
             `no_road_frames` consecutive frames.
    stuck:   after `grace_s` seconds of session time, the speed estimate stays below
             `stuck_speed_mps` for `stuck_after_s` seconds.
    """
    no_road_frames: int = 10
    min_road_frac: float = 0.02
    stuck_speed_mps: float = 0.5
    stuck_after_s: float = 4.0
    grace_s: float = 5.0

    def __post_init__(self) -> None:
        self._no_road = 0
        self._t0: float | None = None
        self._slow_since: float | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> "Watchdog":
        d = d or {}
        return cls(
            no_road_frames=int(d.get("no_road_frames", 10)),
            min_road_frac=float(d.get("min_road_frac", 0.02)),
            stuck_speed_mps=float(d.get("stuck_speed_mps", 0.5)),
            stuck_after_s=float(d.get("stuck_after_s", 4.0)),
            grace_s=float(d.get("grace_s", 5.0)),
        )

    def road_ok(self, on_road: bool, road_frac: float) -> bool:
        return bool(on_road) and float(road_frac) >= self.min_road_frac

    def update(self, t: float, on_road: bool, road_frac: float, speed: float) -> str | None:
        """Feed one frame. Returns a stop reason ("no_road" or "stuck") or None."""
        if self._t0 is None:
            self._t0 = float(t)
        self._no_road = 0 if self.road_ok(on_road, road_frac) else self._no_road + 1
        if self._no_road >= self.no_road_frames:
            return "no_road"
        if (t - self._t0) >= self.grace_s and speed < self.stuck_speed_mps:
            if self._slow_since is None:
                self._slow_since = float(t)
            if (t - self._slow_since) >= self.stuck_after_s:
                return "stuck"
        else:
            self._slow_since = None
        return None


# ------------------------------------------------------------- frame sources
def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


class PngDirSource:
    """Frames from a directory of PNG files, in name order. A session dir's raw/ is used if present."""

    def __init__(self, directory: str | Path):
        d = Path(directory)
        if (d / "raw").is_dir():
            d = d / "raw"
        self.files = sorted(d.glob("*.png"))
        if not self.files:
            raise FileNotFoundError(f"no PNG frames in {d}")
        self._i = 0

    def __len__(self) -> int:
        return len(self.files)

    def __call__(self) -> np.ndarray | None:
        if self._i >= len(self.files):
            return None
        from matplotlib.image import imread  # matplotlib is a core dependency
        img = imread(self.files[self._i])
        self._i += 1
        return to_uint8_rgb(img)


class MssSource:
    """Screen capture of one monitor region with mss. Lazy import; needs the [real] extra."""

    def __init__(self, monitor: dict):
        self.monitor = dict(monitor)
        self._sct = None

    def __call__(self) -> np.ndarray:
        if self._sct is None:
            import mss  # lazy, optional
            self._sct = mss.mss()
        raw = np.asarray(self._sct.grab(self.monitor))     # BGRA
        return np.ascontiguousarray(raw[:, :, 2::-1])     # RGB


# -------------------------------------------------------------- kill switch
class KillSwitch:
    """F12 listener (pynput, lazy import). `triggered` becomes True when the key is pressed."""

    def __init__(self, key: str = "f12"):
        self.key = key
        self._event = threading.Event()
        self._listener = None

    def start(self) -> bool:
        """Start the listener. Returns False when pynput is not importable (no safe live run)."""
        try:
            from pynput import keyboard  # lazy, optional
        except ImportError:
            return False
        target = getattr(keyboard.Key, self.key, None)
        if target is None:
            raise ValueError(f"unknown kill key {self.key!r}")

        def on_press(k):
            if k == target:
                self._event.set()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    @property
    def triggered(self) -> bool:
        return self._event.is_set()

    def trigger(self) -> None:
        """Same effect as pressing the key. Used by tests and on Ctrl+C."""
        self._event.set()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


# ------------------------------------------------------------------ logging
class SessionLogger:
    """Writes runs/<name>/: meta.json, frames.csv, and optional raw/ and overlay/ PNGs."""

    def __init__(self, out_dir: str | Path, meta: dict, *, save_every: int = 0):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_every = int(save_every)
        if self.save_every > 0:
            (self.dir / "raw").mkdir(exist_ok=True)
            (self.dir / "overlay").mkdir(exist_ok=True)
        self.meta = dict(meta)
        self.meta["status"] = "running"
        self.meta["started_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self._write_meta()
        self._fh = open(self.dir / "frames.csv", "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(FRAME_COLUMNS)
        self._closed = False

    def log_frame(self, row: dict) -> None:
        extra = set(row) - set(FRAME_COLUMNS)
        if extra:
            raise KeyError(f"unknown frame columns: {sorted(extra)}")
        self._writer.writerow([row.get(c, "") for c in FRAME_COLUMNS])

    def should_save(self, frame_idx: int) -> bool:
        return self.save_every > 0 and frame_idx % self.save_every == 0

    def save_images(self, frame_idx: int, raw: np.ndarray, overlay: np.ndarray | None = None) -> None:
        from matplotlib.image import imsave
        name = f"f_{frame_idx:06d}.png"
        imsave(self.dir / "raw" / name, np.asarray(raw, dtype=np.uint8))
        if overlay is not None:
            imsave(self.dir / "overlay" / name, np.asarray(overlay, dtype=np.uint8))

    def close(self, stop_reason: str, extra: dict | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._fh.close()
        self.meta["status"] = "finished"
        self.meta["stop_reason"] = stop_reason
        self.meta["ended_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        if extra:
            self.meta.update(extra)
        self._write_meta()

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str),
                                            encoding="utf-8")


# -------------------------------------------------------------------- stats
def latency_stats(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {"n": 0, "mean_ms": None, "p95_ms": None, "max_ms": None, "hz": None}
    a = np.asarray(samples_ms, dtype=float)
    mean = float(a.mean())
    return {"n": int(a.size), "mean_ms": mean, "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(a.max()), "hz": (1000.0 / mean) if mean > 0 else None}


def latency_warnings(stats: dict) -> list[str]:
    out = []
    if stats.get("hz") is not None and stats["hz"] < TARGET_HZ_WARN:
        out.append(f"loop runs at {stats['hz']:.1f} Hz, below {TARGET_HZ_WARN:.0f} Hz")
    if stats.get("p95_ms") is not None and stats["p95_ms"] > LATENCY_P95_WARN_MS:
        out.append(f"loop p95 is {stats['p95_ms']:.0f} ms, above {LATENCY_P95_WARN_MS:.0f} ms")
    return out


# --------------------------------------------------------------- the loop
def _fmt_keys(keys) -> str:
    return ";".join(sorted(keys))


def run_session(*, grab: Callable[[], np.ndarray | None], keys: KeyController, driver: Driver,
                perc: PerceptionConfig, watchdog: Watchdog | None = None,
                action_filter: ActionFilter | None = None, logger: SessionLogger | None = None,
                hz: float = 20.0, max_seconds: float = 60.0, countdown_s: int = 0,
                stop_on_watchdog: bool = True, should_stop: Callable[[], bool] = lambda: False,
                overlay_fn: Callable[..., np.ndarray] | None = None,
                on_frame: Callable[[dict], None] | None = None,
                clock: Callable[[], float] = time.monotonic,
                sleep: Callable[[float], None] = time.sleep,
                timer: Callable[[], float] = time.perf_counter,
                out: Callable[[str], None] = print) -> dict:
    """Run one session. Every exit releases all keys (finally: keys.close()).

    Per frame: grab -> road mask -> on_road / road_frac -> speed (shift of the mask without the
    kart marker) -> Observation -> driver -> action filter -> graceful degradation (off-road
    frame gives Action()) -> watchdog -> keys.apply -> one CSV row -> pace to hz.

    stop_on_watchdog=False (dry run) logs the watchdog reason and keeps going.
    Returns a summary dict with steps, stopped_by, the watchdog reason and latency stats.
    """
    watchdog = watchdog or Watchdog()
    action_filter = action_filter or ActionFilter()
    period = 1.0 / float(hz)
    loop_ms: list[float] = []
    perc_ms: list[float] = []
    n = 0
    stopped_by = "max_seconds"
    reason_wd: str | None = None
    prev_mask_m: np.ndarray | None = None
    last_t: float | None = None
    t_start: float | None = None
    try:
        for i in range(int(countdown_s), 0, -1):
            out(f"starting in {i} ...")
            sleep(1.0)
        while True:
            if should_stop():
                stopped_by = "kill_key"
                break
            t = clock()
            if t_start is None:
                t_start = t
            if t - t_start >= max_seconds:
                stopped_by = "max_seconds"
                break
            loop_t0 = timer()
            frame = grab()
            if frame is None:
                stopped_by = "source_end"
                break
            p0 = timer()
            mask = road_mask_from_rgb(frame, perc.hsv_road_lo, perc.hsv_road_hi)
            on_road, road_frac = frame_signals(mask, perc)
            mask_m = mask_without_marker(mask, perc)
            dt = max(1e-3, (t - last_t) if last_t is not None else period)
            speed = 0.0
            if prev_mask_m is not None:
                dr, dc = estimate_shift(prev_mask_m, mask_m)
                speed = float(np.hypot(dr, dc)) / perc.px_per_m / dt
            prev_mask_m = mask_m
            last_t = t
            obs = obs_from_frame(frame, perc, speed=speed, mask=mask)
            p_ms = (timer() - p0) * 1e3

            action = action_filter(driver.act(obs))
            if not watchdog.road_ok(on_road, road_frac):
                action = Action()        # off the road: release everything, do not steer blind
            reason_wd = watchdog.update(t, on_road, road_frac, speed)
            if reason_wd and stop_on_watchdog:
                action = Action()        # the last frame before a watchdog stop releases keys

            ev0 = len(keys.events)
            keys.apply(action)
            new_events = keys.events[ev0:]
            l_ms = (timer() - loop_t0) * 1e3
            loop_ms.append(l_ms)
            perc_ms.append(p_ms)

            if logger is not None or on_frame is not None:
                row = {
                    "frame": n, "t": round(t - t_start, 4), "dt": round(dt, 4),
                    "loop_ms": round(l_ms, 3), "perc_ms": round(p_ms, 3),
                    "on_road": int(bool(on_road)), "road_frac": round(road_frac, 4),
                    "speed": round(speed, 4), "heading_error": round(obs.heading_error, 5),
                    "lateral_offset": round(obs.lateral_offset, 5),
                    "steer": round(action.steer, 4), "throttle": round(action.throttle, 4),
                    "drift": int(action.drift), "boost": int(action.boost),
                    "keys_held": _fmt_keys(keys.held),
                    "keys_down": _fmt_keys(e.key for e in new_events if e.op == "down"),
                    "keys_up": _fmt_keys(e.key for e in new_events if e.op == "up"),
                    "watchdog": reason_wd or "",
                }
                for k in range(N_RAYS):
                    row[f"ray{k}"] = round(float(obs.rays[k]) * RAY_MAX, 3)
                for k in range(5):
                    row[f"ax{k}"] = round(float(obs.centerline_ahead[k, 0]), 3)
                    row[f"ay{k}"] = round(float(obs.centerline_ahead[k, 1]), 3)
                if on_frame is not None:
                    on_frame(dict(row))
            if logger is not None:
                logger.log_frame(row)
                if logger.should_save(n):
                    img = None
                    if overlay_fn is not None:
                        img = overlay_fn(frame=frame, cfg=perc, mask=mask, obs=obs,
                                         action=action, keys=keys.held, on_road=on_road,
                                         road_frac=road_frac, speed=speed, watchdog=reason_wd)
                    logger.save_images(n, frame, img)

            n += 1
            if reason_wd and stop_on_watchdog:
                stopped_by = f"watchdog_{reason_wd}"
                break
            # pace to the target rate on the injected clock
            sleep(max(0.0, period - (clock() - t)))
    except KeyboardInterrupt:
        stopped_by = "keyboard_interrupt"
    except Exception as exc:
        stopped_by = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        keys.close()        # releases every key of this controller
        stats = {"loop": latency_stats(loop_ms), "perception": latency_stats(perc_ms)}
        stats["warnings"] = latency_warnings(stats["loop"])
        if logger is not None:
            logger.close(stopped_by, extra={"steps": n, "latency": stats,
                                            "watchdog_reason": reason_wd})
    summary = {"steps": n, "stopped_by": stopped_by, "watchdog": reason_wd, "latency": stats}
    out(f"stopped ({stopped_by}) after {n} frames; all keys released")
    return summary
