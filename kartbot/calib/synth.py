"""TEST DATA ONLY. Synthetic record logs (kartbot-record/1) from the legacy simulator.

This module generates SYNTHETIC logs to test the record and fit pipeline without the real game.
The randomness here (timestamp jitter, dropped frames, human mark delay, pixel and measurement
noise) is test-data generation. It is never used by record mode, the real-game adapter or the fit
tool. Nothing here touches a game, a screen, a keyboard or any input device.

Two modes: --direct writes pose numbers with registration noise emulated; --render rasterises the
track, draws the minimap frames (rotating or static), and feeds them through the real
kartbot.real.record.run_record with a scripted clock and scripted keys.

The sim gets exactly the binarised controls a keyboard could produce: steering through
SigmaDelta (one step per control step, dt = 0.05 s) to {-1, 0, +1}, and throttle {-1, 0, +1}
with a 0.05 deadband. Boost pads are removed unless --pads is given.

python -m kartbot.calib.synth --track hairpin --laps 2 --mode rotating|static --render|--direct
       --ppm-true 3.0 --roi 160 --seed 0 [--pads] [--protocol] [--rot-bias 0.0]
       [--quantise-pairwise] --out DIR
-> DIR/{meta.json, frames.csv, events.csv, truth.json}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

from kartbot.env import KartEnv
from kartbot.physics import DEFAULT_PARAMS
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.real.keys import DEFAULT_KEYMAP
from kartbot.real.perception import PerceptionConfig
from kartbot.real.record import (
    RECORD_FORMAT,
    RecordConfig,
    RecordLogger,
    ScriptedKeySource,
    build_meta,
    run_record,
)
from kartbot.real.session import ManualClock
from kartbot.tech.keys import SigmaDelta
from kartbot.tracks import get_track
from kartbot.types import Action

DT = DEFAULT_PARAMS.dt
SUBSTEPS = 4                   # physics substeps per control step (keys change per substep)
ROAD_RGB = (120, 120, 120)
GRASS_RGB = (40, 160, 40)
ICON_RGB = (230, 30, 30)
ICON_RADIUS_PX = 4.0
ICON_NOISE_SIGMA = 4.0
ICON_HSV_LO = (340.0, 0.5, 0.5)     # red wraps around 0: lo > hi
ICON_HSV_HI = (20.0, 1.0, 1.0)
DROP_PROB = 0.02
TIME_JITTER_S = 0.003
MARK_DELAY_RANGE = (0.1, 0.3)
POS_NOISE_PX = 0.15
ANGLE_NOISE_DEG = 0.3
WIDTH_NOISE_PX = 0.5
LAT_NOISE_PX = 0.3
LAUNCH_S = 2.0
ALIGN_HEADING_RAD = 0.05
ALIGN_LAT = 0.15      # fraction of the half width
PLATEAU_MIN_S = 3.5
STRAIGHT_KAPPA_MAX = 0.01      # 1/m
STRAIGHT_MIN_M = 30.0
LAPS_STOP_DELAY_S = 2.0
KF_EVERY = 25                  # frames between synthetic keyframe ids
HALF_PI = math.pi / 2


# ------------------------------------------------------------------ track
def sim_track(name: str, pads: bool):
    tr = get_track(name)
    if not pads:
        tr.boost_pads = []
    return tr


def rasterise_track(track, ppm: float, margin_m: float):
    """Road mask (H, W) bool of the track at ppm, plus the world origin (x0, y1) of pixel (0, 0).

    The road is the set of points inside exactly one of the two edge loops (XOR), so the seam
    of a single polygon does not leave an unfilled strip. Same method as tests/test_perception.py.
    """
    pts = np.vstack([track.left_edge, track.right_edge])
    x0 = pts[:, 0].min() - margin_m
    x1 = pts[:, 0].max() + margin_m
    y0 = pts[:, 1].min() - margin_m
    y1 = pts[:, 1].max() + margin_m
    W = int(round((x1 - x0) * ppm))
    H = int(round((y1 - y0) * ppm))
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    centres = np.column_stack([x0 + (cols.ravel() + 0.5) / ppm, y1 - (rows.ravel() + 0.5) / ppm])
    in_left = MplPath(track.left_edge).contains_points(centres)
    in_right = MplPath(track.right_edge).contains_points(centres)
    return (in_left ^ in_right).reshape(H, W), float(x0), float(y1)


def longest_straight(track):
    """(s_start, s_end) in metres of the longest near-straight run around the loop, or None."""
    t = np.asarray(track.tangents, dtype=float)
    n = len(t)
    head = np.arctan2(t[:, 1], t[:, 0])
    dth = np.angle(np.exp(1j * (np.roll(head, -1) - head)))
    flat = np.abs(dth) / track.ds <= STRAIGHT_KAPPA_MAX
    if not flat.any() or flat.all():
        return None
    s0 = int(np.flatnonzero(~flat)[0])
    best_start, best_len, run, start = 0, 0, 0, 0
    for j in range(1, n + 1):
        k = (s0 + j) % n
        if flat[k]:
            if run == 0:
                start = k
            run += 1
            if run > best_len:
                best_start, best_len = start, run
        else:
            run = 0
    if best_len * track.ds < STRAIGHT_MIN_M:
        return None
    return best_start * track.ds, ((best_start + best_len) % n) * track.ds


def _in_window(s: float, win, length: float) -> bool:
    a, b = win
    return ((s - a) % length) <= ((b - a) % length)


# ------------------------------------------------------------------ driver
class ProtocolDriver:
    """Pure pursuit with the calibration protocol: launch on Up only, plateau on the longest
    straight (Up only, no steer, no drift, no boost). With protocol=True it also adds forced full
    steer windows, drift windows and a boost on the straight once the charge is full."""

    def __init__(self, track, protocol: bool):
        self.track = track
        self.protocol = bool(protocol)
        self.pp = PurePursuitDriver()
        self.straight = longest_straight(track)
        self.reset()

    def reset(self) -> None:
        self._steer_win = None      # (until_t, sign)
        self._drift_win = None      # until_t
        self._steer_done = 0
        self._drift_done = 0
        self._next_drift_t = 3.0
        self._straight_since = None

    def act(self, obs, s: float, t: float):
        """Returns (steer_cont, throttle_cont, drift, boost, tag).

        Launch and plateau hold steer at 0 only while the kart is aligned (small heading error,
        small lateral offset): an unaligned kart with steer 0 drifts off the road, and the
        off-road speed cap then ruins the plateau. Otherwise pure pursuit steers.
        """
        base = self.pp.act(obs)
        L = self.track.length
        aligned = abs(obs.heading_error) < ALIGN_HEADING_RAD and abs(obs.lateral_offset) < ALIGN_LAT
        on_straight = self.straight is not None and _in_window(s, self.straight, L)
        if t < LAUNCH_S and aligned:
            return 0.0, 1.0, False, False, "launch"
        if on_straight and aligned:
            if self._straight_since is None:
                self._straight_since = t
            on_for = t - self._straight_since
            boost = bool(self.protocol and on_for >= PLATEAU_MIN_S and obs.drift_charge >= 1.0)
            return 0.0, 1.0, False, boost, "plateau_boost" if boost else "plateau"
        self._straight_since = None
        if not self.protocol:
            return base.steer, base.throttle, base.drift, base.boost, "pp"
        # protocol extras off the straight
        if self._steer_win is not None and t < self._steer_win[0]:
            return float(self._steer_win[1]), base.throttle, False, False, "full_steer"
        if self._steer_win is None and self._steer_done < 4 and abs(base.steer) > 0.3 and t > 4.0:
            self._steer_win = (t + 1.2, math.copysign(1.0, base.steer))
            self._steer_done += 1
            return float(self._steer_win[1]), base.throttle, False, False, "full_steer"
        if self._drift_win is not None and t < self._drift_win:
            return base.steer, base.throttle, True, False, "drift"
        if (self._drift_win is None and self._drift_done < 6 and t >= self._next_drift_t
                and obs.speed > 15.0):
            self._drift_win = t + 0.8
            self._drift_done += 1
            self._next_drift_t = t + 5.0
            return base.steer, base.throttle, True, False, "drift"
        return base.steer, base.throttle, False, False, "pp"


def _binarise_throttle(thr: float) -> int:
    if thr > 0.05:
        return 1
    if thr < -0.05:
        return -1
    return 0


# --------------------------------------------------------------------- sim
def simulate(track, laps: int, protocol: bool, seed: int) -> dict:
    """Run the legacy sim with binarised controls at the substep rate.

    The sim integrates at dt / SUBSTEPS. Steering goes through SigmaDelta once per substep
    (LegacyKeyAdapter semantics), so the binarised steer is {-1, 0, +1} per substep. Stepping
    the sigma-delta once per 0.05 s control step made the heading flip +-6 deg each frame, which
    is not how a held key behaves. Pose and speed are recorded per control step (pre-step state);
    keys are recorded per substep.
    """
    params = dataclasses.replace(DEFAULT_PARAMS, dt=DT / SUBSTEPS)
    env = KartEnv(track, params, laps=laps, terminate_offtrack=False, seed=seed)
    obs, info = env.reset(seed=seed)
    sd = SigmaDelta()
    drv = ProtocolDriver(track, protocol)
    ctl = {k: [] for k in ("x", "y", "heading", "speed", "lat", "s", "tag")}
    sub = {k: [] for k in ("t", "steer", "thr", "drift", "boost")}
    max_steps = int(env.max_time / DT) + 20
    done = trunc = False
    for _ in range(max_steps):
        st = env._state
        t_ctl = float(env._t)
        for k, v in (("x", st.x), ("y", st.y), ("heading", st.heading), ("speed", st.speed),
                     ("lat", env._lat), ("s", info["s"])):
            ctl[k].append(v)
        sc, tc, dr, bo, tag = drv.act(obs, float(info["s"]), t_ctl)
        ctl["tag"].append(tag)
        thr_bin = float(_binarise_throttle(tc))
        for j in range(SUBSTEPS):
            steer_bin = sd.step(sc)
            act = Action(steer=float(steer_bin), throttle=thr_bin, drift=bool(dr), boost=bool(bo))
            sub["t"].append(t_ctl + j * DT / SUBSTEPS)
            sub["steer"].append(steer_bin)
            sub["thr"].append(thr_bin)
            sub["drift"].append(bool(dr))
            sub["boost"].append(bool(bo))
            obs, _, done, trunc, info = env.step(act)
            if done or trunc:
                break
        if done or trunc:
            break
    out = {k: np.asarray(v) for k, v in ctl.items() if k != "tag"}
    out["tag"] = ctl["tag"]
    out.update({"sub_" + k: np.asarray(v) for k, v in sub.items()})
    out["lap_times"] = [float(x) for x in info["lap_times"]]
    out["finished"] = bool(info["finished"])
    out["max_time"] = float(env.max_time)
    out["n_steps"] = len(ctl["x"])
    return out


def key_events(sim: dict) -> list:
    """(t, kind, name, op) key events, one possible change per substep of the binarised keys."""
    roles = {
        "left": sim["sub_steer"] > 0, "right": sim["sub_steer"] < 0,
        "up": sim["sub_thr"] > 0, "down": sim["sub_thr"] < 0,
        "drift": sim["sub_drift"].astype(bool), "boost": sim["sub_boost"].astype(bool),
    }
    events = []
    for name in ("up", "down", "left", "right", "drift", "boost"):
        held = np.asarray(roles[name], dtype=bool)
        change = np.flatnonzero(np.diff(np.concatenate([[False], held]).astype(int)))
        for k in change:
            cur = bool(held[k])
            events.append((round(float(sim["sub_t"][k]), 6), "key", name, "down" if cur else "up"))
    events.sort(key=lambda e: (e[0], e[2], e[3]))
    return events


# ------------------------------------------------------------------ truth
def _log_pose(sim: dict, mode: str, ppm: float, origin, heading0: float):
    """Truth in the log frame: rotating = start at (0,0) heading pi/2; static = (x - x0, y - y1)."""
    x, y, h = sim["x"], sim["y"], sim["heading"]
    if mode == "rotating":
        alpha = HALF_PI - heading0
        ca, sa = math.cos(alpha), math.sin(alpha)
        dx = (x - x[0]) * ppm
        dy = (y - y[0]) * ppm
        X = ca * dx - sa * dy
        Y = sa * dx + ca * dy
        psi = h + alpha
        return X, Y, psi
    x0, y1 = origin
    X = (x - x0) * ppm
    Y = (y - y1) * ppm
    return X, Y, np.full_like(h, np.nan)


def _truth_dict(sim, track, name, laps, mode, ppm, seed, protocol, pads, rot_bias,
                frame_t, frame_idx, X, Y, psi, on_road) -> dict:
    speed = sim["speed"][frame_idx]
    h = sim["heading"]
    yaw = np.zeros(len(h))
    if len(h) > 1:
        yaw[:-1] = np.angle(np.exp(1j * (h[1:] - h[:-1]))) / DT
        yaw[-1] = yaw[-2]
    return {
        "format": "kartbot-synth-truth/1",
        "synthetic": True,
        "track": name,
        "mode": mode,
        "laps": laps,
        "seed": seed,
        "protocol": bool(protocol),
        "pads": bool(pads),
        "rot_bias": float(rot_bias),
        "ppm_true": float(ppm),
        "length_m": float(track.length),
        "length_px": float(track.length * ppm),
        "width_m": float(track.width),
        "params": asdict(DEFAULT_PARAMS),
        "integration_dt_s": DT / SUBSTEPS,
        "sim_lap_times_s": sim["lap_times"],
        "sim_finished": sim["finished"],
        "mark_times_no_delay_s": [0.0] + list(np.cumsum(sim["lap_times"])[:laps]),
        "frames": {
            "t": [float(v) for v in frame_t],
            "x_px": [float(v) for v in X],
            "y_px": [float(v) for v in Y],
            "psi_rad": [float(v) for v in psi],
            "speed_mps": [float(v) for v in speed],
            "yaw_rate_rad_s": [float(v) for v in yaw[frame_idx]],
            "on_road": [int(v) for v in on_road],
            "tag": [sim["tag"][i] for i in frame_idx],
        },
    }


# ------------------------------------------------------------------ marks
def _marks(sim: dict, laps: int, rng) -> tuple[list, list]:
    """(marks_with_delay_s, marks_no_delay_s): GO and each lap completion, delayed by a human."""
    truth = [0.0] + list(np.cumsum(sim["lap_times"])[:laps])
    delays = rng.uniform(MARK_DELAY_RANGE[0], MARK_DELAY_RANGE[1], size=len(truth))
    return [float(a + d) for a, d in zip(truth, delays)], [float(a) for a in truth]


# --------------------------------------------------------------- the frames
def _sample_frame_times(n_steps: int, rng):
    k = np.arange(n_steps)
    keep = rng.uniform(size=n_steps) >= DROP_PROB
    keep[0] = True
    t = k * DT + rng.normal(0.0, TIME_JITTER_S, size=n_steps)
    t = np.maximum.accumulate(np.maximum(t, 0.0))
    return t[keep], np.flatnonzero(keep)


def _rotating_image(mask, ppm, track_origin, pos_m, psi, roi, rng) -> np.ndarray:
    """One rotating minimap frame: inverse map of the screen model, icon, noise."""
    c = roi / 2.0
    rows, cols = np.mgrid[0:roi, 0:roi]
    fx = (cols + 0.5 - c)
    fy = -(rows + 0.5 - c)                       # F . (s - kart)
    ang = psi - HALF_PI
    ca, sa = math.cos(ang), math.sin(ang)
    wx = pos_m[0] + (ca * fx - sa * fy) / ppm    # w - p = Rz(psi - pi/2) F (s - kart)
    wy = pos_m[1] + (sa * fx + ca * fy) / ppm
    x0, y1 = track_origin
    col_t = np.floor((wx - x0) * ppm).astype(np.int64)
    row_t = np.floor((y1 - wy) * ppm).astype(np.int64)
    H, W = mask.shape
    inside = (row_t >= 0) & (row_t < H) & (col_t >= 0) & (col_t < W)
    road = np.zeros((roi, roi), dtype=bool)
    road[inside] = mask[row_t[inside], col_t[inside]]
    img = np.empty((roi, roi, 3), dtype=np.float64)
    img[:] = GRASS_RGB
    img[road] = ROAD_RGB
    disk = (cols + 0.5 - c) ** 2 + (rows + 0.5 - c) ** 2 <= ICON_RADIUS_PX ** 2
    img[disk] = ICON_RGB
    img += rng.normal(0.0, ICON_NOISE_SIGMA, size=img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _static_base(mask, ox: int, oy: int, roi: int) -> np.ndarray:
    base = np.empty((roi, roi, 3), dtype=np.float64)
    base[:] = GRASS_RGB
    H, W = mask.shape
    sub = base[oy:oy + H, ox:ox + W]
    sub[mask] = ROAD_RGB
    return base


def _static_image(base, u: float, v: float, rng) -> np.ndarray:
    img = base.copy()
    roi = img.shape[0]
    rows, cols = np.mgrid[0:roi, 0:roi]
    disk = (cols + 0.5 - u) ** 2 + (rows + 0.5 - v) ** 2 <= ICON_RADIUS_PX ** 2
    img[disk] = ICON_RGB
    img += rng.normal(0.0, ICON_NOISE_SIGMA, size=img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# -------------------------------------------------------------- generation
def generate(*, track_name: str, laps: int, mode: str, render: bool, ppm: float, roi: int,
             seed: int, pads: bool, protocol: bool, rot_bias: float, quantise: bool,
             out_dir) -> dict:
    if mode not in ("rotating", "static"):
        raise ValueError("mode must be rotating or static")
    if laps < 1:
        raise ValueError("laps must be >= 1")
    rng = np.random.default_rng(seed)
    track = sim_track(track_name, pads)
    sim = simulate(track, laps, protocol, seed)
    if not sim["lap_times"]:
        raise RuntimeError("the sim did not complete a lap; check the track and laps")

    marks_abs, marks_true = _marks(sim, laps, rng)
    stop_t = marks_abs[-1] + LAPS_STOP_DELAY_S
    frame_t_all, keep = _sample_frame_times(sim["n_steps"], rng)
    in_range = frame_t_all <= stop_t
    frame_t, keep = frame_t_all[in_range], keep[in_range]
    events = key_events(sim)
    events += [(round(m, 6), "mark", "lap", "") for m in marks_abs]
    events.sort(key=lambda e: (e[0], e[1] != "mark"))

    heading0 = float(sim["heading"][0])
    if mode == "static":
        margin = 5.0
        pts = np.vstack([track.left_edge, track.right_edge])
        extent = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) + 2.0 * margin
        ppm_used = min(ppm, roi / extent)
        mask, x0, y1 = rasterise_track(track, ppm_used, margin)
        H, W = mask.shape
        if H > roi or W > roi:
            raise ValueError("track does not fit the ROI at this scale; lower --ppm-true or raise --roi")
        ox, oy = (roi - W) // 2, (roi - H) // 2
        origin = (x0, y1)
        X_all, Y_all, psi_all = _log_pose(sim, mode, ppm_used, origin, heading0)
        ppm_true = ppm_used
    else:
        ppm_true = ppm
        mask, x0, y1 = rasterise_track(track, ppm, 20.0)
        origin = (x0, y1)
        X_all, Y_all, psi_all = _log_pose(sim, mode, ppm, origin, heading0)
        ox = oy = 0

    if rot_bias and mode == "rotating":
        psi_all = HALF_PI + (1.0 + rot_bias) * (sim["heading"] - heading0)

    on_road_all = np.abs(sim["lat"]) <= track.width / 2.0
    X = X_all[keep]
    Y = Y_all[keep]
    psi = psi_all[keep]
    on_road = on_road_all[keep]
    lat_px = -sim["lat"][keep] * ppm_true

    if quantise and mode == "rotating":
        Xq = np.empty_like(X)
        Yq = np.empty_like(Y)
        Xq[0], Yq[0] = X[0], Y[0]
        for i in range(1, len(X)):
            Xq[i] = Xq[i - 1] + np.round(X[i] - X[i - 1])
            Yq[i] = Yq[i - 1] + np.round(Y[i] - Y[i - 1])
        X, Y = Xq, Yq

    meta_base = build_meta(
        rec=RecordConfig(minimap_mode=mode, hz=1.0 / DT,
                         icon_hsv_lo=ICON_HSV_LO if mode == "static" else None,
                         icon_hsv_hi=ICON_HSV_HI if mode == "static" else None),
        perc=PerceptionConfig(hsv_road_lo=(0.0, 0.0, 0.25), hsv_road_hi=(360.0, 0.2, 0.8),
                              kart_px=(roi / 2.0, roi / 2.0) if mode == "rotating" else (0.0, 0.0),
                              px_per_m=float(ppm_true), kart_heading_rad=HALF_PI),
        cfg={}, keymap=dict(DEFAULT_KEYMAP), map_name=track_name, laps=laps,
        note="SYNTHETIC test data, not a recording", debug_frames=0, argv=sys.argv)
    meta_base["format"] = RECORD_FORMAT
    meta_base["synthetic"] = {"generator": "kartbot.calib.synth", "mode": mode,
                              "render": bool(render), "seed": int(seed), "ppm_true": float(ppm_true),
                              "rot_bias": float(rot_bias), "quantise_pairwise": bool(quantise),
                              "protocol": bool(protocol), "pads": bool(pads)}
    out_dir = Path(out_dir)
    logger = RecordLogger(out_dir, meta_base, debug_frames=0)

    if render:
        clock = ManualClock(0.0)
        roi_rng = np.random.default_rng(seed + 1)
        if mode == "static":
            base = _static_base(mask, ox, oy, roi)
        frames_img = []
        for i in range(len(frame_t)):
            if mode == "rotating":
                pos = (float(sim["x"][keep[i]]), float(sim["y"][keep[i]]))
                frames_img.append(_rotating_image(mask, ppm_true, origin, pos,
                                                  float(sim["heading"][keep[i]]), roi, roi_rng))
            else:
                u = float((sim["x"][keep[i]] - x0) * ppm_true + ox)
                v = float((y1 - sim["y"][keep[i]]) * ppm_true + oy)
                frames_img.append(_static_image(base, u, v, roi_rng))
        it = iter(range(len(frames_img)))

        def grab():
            i = next(it, None)
            if i is None:
                return None
            clock.t = float(frame_t[i])
            return frames_img[i]

        rec = RecordConfig(minimap_mode=mode, hz=1.0 / DT,
                           icon_hsv_lo=ICON_HSV_LO if mode == "static" else None,
                           icon_hsv_hi=ICON_HSV_HI if mode == "static" else None)
        perc = PerceptionConfig(hsv_road_lo=(0.0, 0.0, 0.25), hsv_road_hi=(360.0, 0.2, 0.8),
                                kart_px=(roi / 2.0, roi / 2.0) if mode == "rotating" else (0.0, 0.0),
                                px_per_m=float(ppm_true), kart_heading_rad=HALF_PI)
        run_record(grab=grab, key_source=ScriptedKeySource(events), perc=perc,
            rec=rec, logger=logger, clock=clock, sleep=clock.sleep, max_seconds=1e9,
            laps=laps, countdown_s=0.0, debug_frames=0, out=lambda *_: None)
    else:
        t0 = float(frame_t[0])
        ev_i = 0
        held = {r: False for r in ("up", "down", "left", "right", "drift", "boost")}
        prev_t = None
        for i in range(len(frame_t)):
            t = float(frame_t[i]) - t0
            while ev_i < len(events) and events[ev_i][0] <= float(frame_t[i]) + 1e-9:
                te, kind, name, op = events[ev_i]
                if kind == "key":
                    held[name] = op == "down"
                ev_i += 1
            dt_row = DT if prev_t is None else t - prev_t
            prev_t = t
            row = {
                "frame": i, "t": t, "dt": dt_row,
                "grab_ms": 0.0, "proc_ms": 0.0, "dup": 0,
                "on_road": int(on_road[i]), "road_frac": 0.5 if on_road[i] else 0.0,
                "conf": 1.0, "valid": 1, "kf": int(i // KF_EVERY),
                "x_px": float(X[i] + rng.normal(0.0, POS_NOISE_PX)) if mode == "rotating"
                        else float(X[i]),
                "y_px": float(Y[i] + rng.normal(0.0, POS_NOISE_PX)) if mode == "rotating"
                        else float(Y[i]),
                "psi_rad": float(psi[i] + math.radians(rng.normal(0.0, ANGLE_NOISE_DEG)))
                           if mode == "rotating" else float("nan"),
                "u_px": float("nan") if mode == "rotating" else float(X[i] + ox),
                "v_px": float("nan") if mode == "rotating" else float(-Y[i] + oy),
                "width_px": float(track.width * ppm_true + rng.normal(0.0, WIDTH_NOISE_PX))
                            if on_road[i] else float("nan"),
                "lat_px": float(lat_px[i] + rng.normal(0.0, LAT_NOISE_PX)) if on_road[i]
                          else float("nan"),
                "k_up": int(held["up"]), "k_down": int(held["down"]),
                "k_left": int(held["left"]), "k_right": int(held["right"]),
                "k_drift": int(held["drift"]), "k_boost": int(held["boost"]),
            }
            if mode == "static":
                row["valid"] = 1
            logger.log_frame(row)
        for (te, kind, name, op) in events:
            if t0 <= te <= float(frame_t[-1]) + 1e-9:
                logger.log_event(round(te - t0, 4), kind, name, op)
        logger.log_event(round(float(frame_t[-1]) - t0, 4), "stop", "laps", "")
        logger.close("laps")

    truth = _truth_dict(sim, track, track_name, laps, mode, ppm_true, seed, protocol, pads,
                        rot_bias, frame_t, keep, X_all[keep], Y_all[keep], psi_all[keep], on_road)
    truth["marks_delayed_s"] = marks_abs
    truth["marks_true_s"] = marks_true
    truth["n_frames"] = int(len(frame_t))
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
    return {"dir": str(out_dir), "n_frames": int(len(frame_t)), "sim_lap_times": sim["lap_times"],
            "ppm_true": float(ppm_true), "length_px": float(track.length * ppm_true)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kartbot.calib.synth",
                                 description="TEST DATA ONLY: synthetic record logs from the sim.")
    ap.add_argument("--track", required=True)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--mode", choices=["rotating", "static"], default="rotating")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--render", action="store_true", help="draw minimap frames and run run_record")
    g.add_argument("--direct", action="store_true", help="write pose numbers directly (default)")
    ap.add_argument("--ppm-true", type=float, default=3.0)
    ap.add_argument("--roi", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pads", action="store_true", help="keep boost pads")
    ap.add_argument("--protocol", action="store_true", help="forced drift, boost and full-steer windows")
    ap.add_argument("--rot-bias", type=float, default=0.0)
    ap.add_argument("--quantise-pairwise", action="store_true",
                    help="old biased integer-pairwise estimator emulation (rotating, direct)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    info = generate(track_name=args.track, laps=args.laps, mode=args.mode, render=args.render,
                    ppm=args.ppm_true, roi=args.roi, seed=args.seed, pads=args.pads,
                    protocol=args.protocol, rot_bias=args.rot_bias,
                    quantise=args.quantise_pairwise, out_dir=args.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
