"""Resampling, segmenting, smoothing, key-state alignment and loop closure for one record log.

Pure numpy. Positions are minimap px (y up). Angles are radians. Time is the log clock in seconds.
Follows docs/RECORD_PLAN.md sections 4.3 and 4.4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GRID_HZ = 20.0
MAX_GAP_S = 0.3
MAX_INVALID_RUN = 6
POS_WIN_S = 0.5           # position smoothing / speed derivative window
ACC_WIN_S = 1.0           # acceleration window (derivative of speed)
ORDER = 2
LAG_MAX_S = 0.4
LAG_MIN_CORR = 0.3
CLOSURE_REFUSE_PCT = 5.0


def win_len(seconds: float, hz: float) -> int:
    """Odd sample count for a window of the given length."""
    return 2 * int(round(seconds * hz / 2.0)) + 1


def sg_coeffs(window: int, order: int, deriv: int, dt: float) -> np.ndarray:
    """Savitzky-Golay filter coefficients (least-squares polynomial, centred window)."""
    half = window // 2
    k = np.arange(-half, half + 1, dtype=float) * dt
    A = np.vander(k, order + 1, increasing=True)
    pinv = np.linalg.pinv(A)
    return math.factorial(deriv) * pinv[deriv]


def sg_filter(y: np.ndarray, window: int, order: int, deriv: int, dt: float) -> np.ndarray:
    """Smoothed value or derivative of a uniformly sampled 1-D signal (edges padded)."""
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return np.full(len(y), np.nan)
    c = sg_coeffs(window, order, deriv, dt)
    half = window // 2
    yp = np.pad(y, half, mode="edge")
    return np.correlate(yp, c, mode="valid")


def arc_length(x: np.ndarray, y: np.ndarray) -> float:
    d = np.hypot(np.diff(x), np.diff(y))
    return float(np.sum(d))


@dataclass
class Trajectory:
    hz: float
    minimap_mode: str
    t: np.ndarray                      # grid times (s)
    x: np.ndarray                      # px, NaN outside valid segments
    y: np.ndarray
    psi: np.ndarray                    # unwrapped heading (rotating), NaN otherwise
    seg: np.ndarray                    # segment id per grid point, -1 outside
    segments: list                     # [(i0, i1)] grid index ranges, i1 exclusive
    keys: dict                         # role -> bool grid, lag applied
    key_lag_s: float
    key_lag_corr: float | None
    marks: np.ndarray
    on_road: np.ndarray                # bool grid (nearest frame)
    width_px: np.ndarray               # grid (nearest frame), NaN off road
    valid_frac: float
    kin: dict = field(default_factory=dict)   # filled by kinematics()
    warnings: list = field(default_factory=list)

    @property
    def dt(self) -> float:
        return 1.0 / self.hz


def _segments_from_frames(t, frame, valid) -> list:
    """Split valid frames into segments at gaps > MAX_GAP_S or invalid runs > MAX_INVALID_RUN."""
    vi = np.flatnonzero(valid)
    if vi.size == 0:
        return []
    breaks = [0]
    for j in range(1, vi.size):
        a, b = vi[j - 1], vi[j]
        gap_t = t[b] - t[a]
        n_between = int(frame[b] - frame[a]) - 1
        if gap_t > MAX_GAP_S or n_between > MAX_INVALID_RUN:
            breaks.append(j)
    breaks.append(vi.size)
    return [(vi[breaks[k]], vi[breaks[k + 1] - 1]) for k in range(len(breaks) - 1)
            if breaks[k + 1] - breaks[k] >= 2]


def _key_grid(log, role: str, grid: np.ndarray, lag: float) -> np.ndarray:
    """Key state for one role on the grid, from the per-frame k_<role> columns (the listener state
    at each frame capture; zero-order hold). Events.csv is not used: a key already held when the
    recording starts has no down event, but its frame flag is set. The motion at grid time tau
    answers the key state at tau - lag."""
    t = log.frames["t"]
    col = log.frames["k_" + role] > 0.5
    idx = np.searchsorted(t, grid - lag, side="right") - 1
    out = np.zeros(grid.shape, dtype=bool)
    ok = idx >= 0
    out[ok] = col[idx[ok]]
    return out


def kinematics(traj: Trajectory) -> dict:
    """Smoothed position, velocity, speed (px/s), acceleration (px/s^2), yaw rate (rad/s).
    Computed per segment so no filter window crosses a gap."""
    n = len(traj.t)
    out = {k: np.full(n, np.nan) for k in ("xs", "ys", "vx", "vy", "v", "a", "yaw")}
    w_pos = win_len(POS_WIN_S, traj.hz)
    w_acc = win_len(ACC_WIN_S, traj.hz)
    dt = traj.dt
    for sid, (i0, i1) in enumerate(traj.segments):
        sl = slice(i0, i1 + 1)
        x, y = traj.x[sl], traj.y[sl]
        out["xs"][sl] = sg_filter(x, w_pos, ORDER, 0, dt)
        out["ys"][sl] = sg_filter(y, w_pos, ORDER, 0, dt)
        vx = sg_filter(x, w_pos, ORDER, 1, dt)
        vy = sg_filter(y, w_pos, ORDER, 1, dt)
        out["vx"][sl], out["vy"][sl] = vx, vy
        v = np.hypot(vx, vy)
        out["v"][sl] = v
        out["a"][sl] = sg_filter(v, w_acc, ORDER, 1, dt)
        if traj.minimap_mode == "rotating":
            out["yaw"][sl] = sg_filter(traj.psi[sl], w_pos, ORDER, 1, dt)
    traj.kin = out
    return out


def _estimate_lag(traj: Trajectory, log) -> tuple[float, float | None]:
    """Key-to-motion lag from the cross-correlation of (right - left) with the yaw rate."""
    # left turns the kart counter-clockwise: heading (and yaw rate) increases
    steer = (_key_grid(log, "left", traj.t, 0.0).astype(float)
             - _key_grid(log, "right", traj.t, 0.0).astype(float))
    yaw = traj.kin["yaw"]
    ok = np.isfinite(yaw)
    best_lag, best_corr = 0.0, -np.inf
    max_k = int(round(LAG_MAX_S * traj.hz))
    for k in range(max_k + 1):
        s_shift = np.full_like(steer, np.nan)
        s_shift[k:] = steer[:len(steer) - k] if k else steer
        m = ok & np.isfinite(s_shift)
        if m.sum() < 10:
            continue
        a, b = yaw[m], s_shift[m]
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best_corr:
            best_lag, best_corr = k / traj.hz, c
    if not math.isfinite(best_corr) or best_corr < LAG_MIN_CORR:
        return 0.0, (None if not math.isfinite(best_corr) else float(best_corr))
    return best_lag, float(best_corr)


def build(log, *, key_lag_s: float | str | None = "auto", hz: float = GRID_HZ) -> Trajectory:
    """Resample valid frames to a uniform grid, segment, and align key states.

    key_lag_s: "auto" (or None) estimates the lag by cross-correlation (rotating only); a float is
    used as given. If the correlation is weak the lag is set to 0 and the warning is recorded.
    """
    frames = log.frames
    t = frames["t"]
    frame = frames["frame"]
    x_raw, y_raw, psi_raw = frames["x_px"], frames["y_px"], frames["psi_rad"]
    valid = (frames["valid"] == 1) & np.isfinite(x_raw) & np.isfinite(y_raw)
    if log.minimap_mode == "rotating":
        valid &= np.isfinite(psi_raw)
    segs = _segments_from_frames(t, frame, valid)
    if not segs:
        raise ValueError(f"{log.name}: no valid frames to build a trajectory from")
    t0, t1 = float(t[segs[0][0]]), float(t[segs[-1][1]])
    n = int(math.floor((t1 - t0) * hz)) + 1
    grid = t0 + np.arange(n) / hz
    X = np.full(n, np.nan)
    Y = np.full(n, np.nan)
    P = np.full(n, np.nan)
    seg_id = np.full(n, -1, dtype=int)
    seg_bounds = []
    for sid, (a, b) in enumerate(segs):
        lo, hi = t[a], t[b]
        m = (grid >= lo) & (grid <= hi)
        if log.minimap_mode == "rotating":
            psi_seg = np.unwrap(psi_raw[a:b + 1])
            P[m] = np.interp(grid[m], t[a:b + 1], psi_seg)
        X[m] = np.interp(grid[m], t[a:b + 1], x_raw[a:b + 1])
        Y[m] = np.interp(grid[m], t[a:b + 1], y_raw[a:b + 1])
        seg_id[m] = len(seg_bounds)
        idx = np.flatnonzero(m)
        seg_bounds.append((int(idx[0]), int(idx[-1]) + 1))

    near = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    on_road = frames["on_road"][near] == 1
    width = frames["width_px"][near]

    traj = Trajectory(hz=hz, minimap_mode=log.minimap_mode, t=grid, x=X, y=Y, psi=P, seg=seg_id,
                      segments=seg_bounds, keys={}, key_lag_s=0.0, key_lag_corr=None,
                      marks=log.marks(), on_road=on_road, width_px=width,
                      valid_frac=float(np.mean(valid)))
    kinematics(traj)
    if key_lag_s in ("auto", None):
        if log.minimap_mode == "rotating":
            lag, corr = _estimate_lag(traj, log)
            traj.key_lag_corr = corr
            if corr is None or corr < LAG_MIN_CORR:
                traj.warnings.append("key lag: correlation too weak, lag set to 0 s")
            traj.key_lag_s = lag
        else:
            traj.warnings.append("key lag: static mode has no yaw signal, lag set to 0 s")
            traj.key_lag_s = 0.0
    else:
        traj.key_lag_s = float(key_lag_s)
    for role in ("up", "down", "left", "right", "drift", "boost"):
        traj.keys[role] = _key_grid(log, role, grid, traj.key_lag_s)
    return traj


def laps_from_marks(traj: Trajectory, min_coverage: float = 0.9) -> list:
    """Full laps between consecutive F9 marks. Each: dict(i0, i1, t0, t1, coverage, ok)."""
    out = []
    g = traj.t
    for j in range(len(traj.marks) - 1):
        t0, t1 = float(traj.marks[j]), float(traj.marks[j + 1])
        i0 = int(math.ceil((t0 - g[0]) * traj.hz - 1e-9))
        i1 = int(math.floor((t1 - g[0]) * traj.hz + 1e-9))
        i1 = min(i1, len(g) - 1)
        if i1 <= i0:
            out.append({"i0": i0, "i1": i0, "t0": t0, "t1": t1, "coverage": 0.0, "ok": False})
            continue
        cov = float(np.mean(traj.seg[i0:i1 + 1] >= 0))
        out.append({"i0": i0, "i1": i1, "t0": t0, "t1": t1, "coverage": cov,
                    "ok": cov >= min_coverage})
    return out


def lap_arc_length(traj: Trajectory, lap: dict) -> float:
    xs, ys = traj.kin["xs"], traj.kin["ys"]
    sl = slice(lap["i0"], lap["i1"] + 1)
    x, y = xs[sl], ys[sl]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    return arc_length(x[m], y[m])


def close_loops(traj: Trajectory, laps: list) -> dict:
    """Rotating loop closure (rotation-bias correction).

    The heading change over a closed lap is 2 pi per lap. Measured per lap between F9 marks it is
    NOT usable: the marks are 0.1-0.3 s late, and a lap window then contains a few tenths of a
    second of turning, which forces a wrong k and a ~6 percent scale (found on synthetic logs).
    The correction is therefore one scale for the whole block of consecutive full laps, from the
    first lap start to the last lap end: the start straight turns by nothing, so the block must turn
    by 2 pi n. If it does not close within a quarter turn, no correction is applied and
    heading_ok is False (lap length is then refused). Increments are scaled, the heading is
    re-integrated and the position is rebuilt from the body-frame displacements.

    Returns closure errors in % of lap length, before and after the correction (measured between
    the two marks of each lap, not after an end-point removal), and the corrected x, y, psi."""
    out = {"x": traj.x.copy(), "y": traj.y.copy(), "psi": traj.psi.copy(),
           "closure_before_pct": [], "closure_after_pct": [], "k": [], "scale": [],
           "heading_ok": True, "heading_err_rad": None}
    if traj.minimap_mode != "rotating":
        return out
    n = len(traj.t)
    scale_inc = np.ones(n)
    ok_laps = [lp for lp in laps if lp["ok"]]
    if ok_laps:
        first, last = ok_laps[0], ok_laps[-1]
        block = len(ok_laps)
        H = float(traj.psi[last["i1"]] - traj.psi[first["i0"]])
        err = H - 2 * math.pi * block
        out["heading_err_rad"] = err
        if abs(err) <= 0.5 * math.pi and abs(H) > 1e-9:
            s = 2 * math.pi * block / H
            scale_inc[first["i0"]:last["i1"] + 1] = s
            out["scale_session"] = float(s)
        else:
            out["heading_ok"] = False
    for lap in laps:
        if not lap["ok"]:
            out["closure_before_pct"].append(None)
            out["closure_after_pct"].append(None)
            out["k"].append(None)
            out["scale"].append(None)
            continue
        i0, i1 = lap["i0"], lap["i1"]
        L = lap_arc_length(traj, lap)
        err_before = math.hypot(traj.x[i1] - traj.x[i0], traj.y[i1] - traj.y[i0])
        out["closure_before_pct"].append(100.0 * err_before / L if L > 0 else None)
        out["k"].append(block if out["heading_ok"] else None)
        out["scale"].append(out.get("scale_session"))
    # corrected heading: cumulative sum of scaled per-step increments, within each valid segment
    psi_c = traj.psi.copy()
    x_c = traj.x.copy()
    y_c = traj.y.copy()
    for (a, b) in traj.segments:
        idx = np.arange(a, b + 1)
        dpsi = np.diff(traj.psi[a:b + 1], prepend=traj.psi[a])
        dpsi = dpsi * scale_inc[a:b + 1]
        psi_seg = traj.psi[a] + np.cumsum(dpsi) - dpsi[0] if len(idx) else psi_c[a:b + 1]
        psi_c[a:b + 1] = psi_seg
        dx = np.diff(traj.x[a:b + 1], prepend=traj.x[a])
        dy = np.diff(traj.y[a:b + 1], prepend=traj.y[a])
        # body-frame displacement under the logged heading, re-rotated by the corrected heading
        c0, s0 = np.cos(-traj.psi[a:b + 1]), np.sin(-traj.psi[a:b + 1])
        bx = c0 * dx - s0 * dy
        by = s0 * dx + c0 * dy
        c1, s1 = np.cos(psi_seg), np.sin(psi_seg)
        wx = c1 * bx - s1 * by
        wy = s1 * bx + c1 * by
        wx[0] = 0.0
        wy[0] = 0.0
        x_c[a:b + 1] = traj.x[a] + np.cumsum(wx)
        y_c[a:b + 1] = traj.y[a] + np.cumsum(wy)
    out["x"], out["y"], out["psi"] = x_c, y_c, psi_c
    for lap, kk in zip(laps, out["k"]):
        if not lap["ok"] or kk is None:
            out["closure_after_pct"].append(None)
            continue
        L = lap_arc_length(traj, lap)
        i0, i1 = lap["i0"], lap["i1"]
        e = math.hypot(x_c[i1] - x_c[i0], y_c[i1] - y_c[i0])
        out["closure_after_pct"].append(100.0 * e / L if L > 0 else None)
    return out
