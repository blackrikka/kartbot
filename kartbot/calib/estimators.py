"""One function per calibrated quantity. Each returns an Estimate.

Measurements are made in minimap px and seconds. Metre values are added afterwards by
apply_anchor() (see fit.py) and only when an anchor exists. Scale-free quantities (seconds,
ratios, rad/s, 1/s) never need an anchor. Uncertainty: a segment bootstrap (500 reps,
np.random.default_rng(0): statistics, not game input) combined by root-sum-square with the
stated systematic terms. See docs/RECORD_PLAN.md section 4.5 and 5.1.

Nothing here sends input, touches a game or uses randomness other than the bootstrap resampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kartbot.calib.trajectory import Trajectory, laps_from_marks

BOOTSTRAP_REPS = 500
Z95 = 1.959964
LAP_SYS_REL = 0.02            # racing-line bias (plan 4.4)
LAP_STAT_REL_1LAP = 0.015     # used when only one lap exists
PLATEAU_MIN_S = 2.0
PLATEAU_ACC_REL = 0.03
PLATEAU_SPREAD_WARN = 0.10
LAUNCH_START_FRAC = 0.05
LAUNCH_END_FRAC = 0.9
FULL_STEER_MIN_S = 0.3
FULL_STEER_SKIP_S = 0.25   # half the 0.5 s yaw window: the SG edge smears the start of a steer
DRIFT_MIN_S = 0.5
BOOST_WINDOW_S = 2.0          # plateau exclusion after a boost press
BOOST_RESP_FRAC = 0.05        # rise over 0.5 s needed to count an activation (plan said 3 sigma)
BOOST_MIN_N = 2
YAW_MIN_N = 20
YAW_CI_MAX_REL = 0.15
YAW_SPEED_MIN_FRAC = 0.4
SPEED_BINS = (0.4, 0.55, 0.7, 0.85, 1.01)  # fractions of the plateau speed
COLLISION_ACC_FRAC = 0.8


@dataclass
class Estimate:
    key: str
    kind: str                     # length | speed | accel | time | scalefree
    unit: str                     # px, px/s, px/s2 (anchor-dependent) or s, rad/s, 1/s, ratio
    status: str = "ok"            # ok | not_identifiable | needs_anchor | px_only_not_road_width
    reason: str = ""
    value: float | None = None    # in unit (px-based values before the anchor is applied)
    sigma: float | None = None
    ci95: tuple | None = None
    n: int = 0
    method: str = ""
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    metres: dict | None = None    # filled by fit.apply_anchor: value_m, sigma_m, ci95_m, unit_m

    def as_dict(self) -> dict:
        d = {"status": self.status, "reason": self.reason, "kind": self.kind,
             "unit": self.unit, "value": _f(self.value), "sigma": _f(self.sigma),
             "ci95": None if self.ci95 is None else [_f(self.ci95[0]), _f(self.ci95[1])],
             "n": int(self.n), "method": self.method, "notes": list(self.notes),
             "extra": {k: _f(v) if isinstance(v, (int, float, np.floating)) else v
                       for k, v in self.extra.items()}}
        if self.metres is not None:
            d["metres"] = self.metres
        return d


def _f(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def refuse(key: str, kind: str, unit: str, reason: str, n: int = 0) -> Estimate:
    return Estimate(key=key, kind=kind, unit=unit, status="not_identifiable", reason=reason, n=n)


# ------------------------------------------------------------------ statistics
def wmedian(values, weights) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.size == 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def bootstrap(units: list, stat, reps: int = BOOTSTRAP_REPS, seed: int = 0):
    """Resample whole units with replacement; returns (sigma, ci_lo, ci_hi) of stat(units)."""
    n = len(units)
    if n < 2:
        return None, None, None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, size=n)
        v = stat([units[i] for i in idx])
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < reps // 2:
        return None, None, None
    arr = np.asarray(vals)
    return float(np.std(arr, ddof=1)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _ci(value: float, sigma_total: float) -> tuple:
    return (value - Z95 * sigma_total, value + Z95 * sigma_total)


# ------------------------------------------------------------------ segments
@dataclass
class Pool:
    trajs: list
    logs: list
    laps: list = field(default_factory=list)       # dict(ti, i0, i1, t0, t1, coverage, ok, length_px, closure_*)
    plateaus: list = field(default_factory=list)   # dict(ti, i0, i1, v, dur, width)
    launches: list = field(default_factory=list)   # dict(ti, i0, i1)
    full: list = field(default_factory=list)       # dict(ti, i0, i1)
    drifts: list = field(default_factory=list)     # dict(ti, i0, i1, full, up)
    boosts: list = field(default_factory=list)     # dict(ti, p, active, ratio, dur)
    boost_win: list = field(default_factory=list)  # per trajectory: bool grid (plateau exclusion)
    boost_press: list = field(default_factory=list)  # per trajectory: grid indices of presses
    warnings: list = field(default_factory=list)
    v_plat: float = float("nan")                   # px/s (weighted median of plateau medians)
    v_plat_spread: float = float("nan")


GAP_CLOSE_S = 0.15   # key chatter (a single substep of sigma-delta output) must not split a run


def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill interior False gaps of at most max_gap samples between two True runs."""
    m = np.asarray(mask, dtype=bool).copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            m[a:b] = True
    return m


def _runs(mask: np.ndarray, min_len: int, gap: int = 0):
    """(i0, i1) runs of True with length >= min_len; i1 exclusive. Gaps of up to `gap` samples
    inside a run are closed first."""
    out = []
    mask = _close_gaps(mask, gap) if gap else np.asarray(mask, dtype=bool)
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if b - a >= min_len:
            out.append((int(a), int(b)))
    return out


def _boost_presses(traj: Trajectory, log) -> list:
    """Grid index of each boost press (rising edge of k_boost in the frames, lag applied)."""
    col = log.frames["k_boost"] > 0.5
    prev = np.concatenate([[False], col[:-1]])
    rises = np.flatnonzero(col & ~prev)
    out = []
    for r in rises:
        i = int(np.searchsorted(traj.t, log.frames["t"][r] + traj.key_lag_s))
        if i < len(traj.t):
            out.append(i)
    return out


def collect(trajs: list, logs: list) -> Pool:
    """Laps (between F9 marks) and boost presses. Plateau, launch and steering runs are found
    afterwards, once the plateau speed is known (find_plateaus, find_launches, find_steering)."""
    pool = Pool(trajs=trajs, logs=logs)
    for ti, (traj, log) in enumerate(zip(trajs, logs)):
        boost_press = _boost_presses(traj, log)
        boost_win = np.zeros(len(traj.t), dtype=bool)
        for p in boost_press:
            boost_win[p:p + int(round(BOOST_WINDOW_S * traj.hz)) + 1] = True
        pool.boost_press.append(boost_press)
        pool.boost_win.append(boost_win)
        for lap in laps_from_marks(traj):
            pool.laps.append({"ti": ti, **lap})
    return pool


def find_plateaus(pool: Pool) -> None:
    for ti, traj in enumerate(pool.trajs):
        v, a = traj.kin["v"], traj.kin["a"]
        up = traj.keys["up"]
        others = traj.keys["down"] | traj.keys["left"] | traj.keys["right"] | traj.keys["drift"] \
            | traj.keys["boost"]
        on_road = traj.on_road & (traj.seg >= 0)
        ok = (on_road & up & ~others & ~pool.boost_win[ti] & np.isfinite(v)
              & np.isfinite(a) & (v > 0))
        ok &= np.abs(a) < PLATEAU_ACC_REL * np.where(np.isfinite(v), v, 0.0)
        gap = int(round(GAP_CLOSE_S * traj.hz))
        for i0, i1 in _runs(ok, int(round(PLATEAU_MIN_S * traj.hz)), gap=gap):
            seg_v = v[i0:i1]
            pool.plateaus.append({"ti": ti, "i0": i0, "i1": i1, "v": float(np.median(seg_v)),
                                  "dur": (i1 - i0) / traj.hz,
                                  "width": float(np.nanmedian(traj.width_px[i0:i1]))})
    if not pool.plateaus:
        pool.v_plat = float("nan")
        return
    vals = [p["v"] for p in pool.plateaus]
    w = [p["dur"] for p in pool.plateaus]
    pool.v_plat = wmedian(vals, w)
    lo, hi = min(vals), max(vals)
    pool.v_plat_spread = (hi - lo) / pool.v_plat if pool.v_plat > 0 else float("nan")
    if pool.v_plat_spread > PLATEAU_SPREAD_WARN:
        pool.warnings.append(f"plateau levels spread {100 * pool.v_plat_spread:.1f} percent "
                             "(boost or pad interference?)")


def find_steering(pool: Pool) -> None:
    """Full-steer runs (exactly one arrow, no drift, >= 0.3 s, first 0.15 s dropped), and drift
    runs (drift held >= 0.5 s). Collision guard: |a| <= 0.8 v_plat."""
    for ti, traj in enumerate(pool.trajs):
        v, a = traj.kin["v"], traj.kin["a"]
        one = traj.keys["left"] ^ traj.keys["right"]
        on_road = traj.on_road & (traj.seg >= 0)
        grip = one & ~traj.keys["drift"] & ~pool.boost_win[ti] & on_road
        grip &= np.isfinite(v) & np.isfinite(a)
        if np.isfinite(pool.v_plat):
            grip &= np.abs(np.where(np.isfinite(a), a, 0.0)) <= COLLISION_ACC_FRAC * pool.v_plat
        skip = int(round(FULL_STEER_SKIP_S * traj.hz))
        # NO gap closing here: a full steer is one arrow held without a break. Partial steer makes
        # the keys chatter (sigma-delta zeros), and closing those gaps would count it as full.
        for i0, i1 in _runs(grip, int(round(FULL_STEER_MIN_S * traj.hz))):
            j0 = min(i1, i0 + skip)
            if i1 - j0 >= int(round(FULL_STEER_MIN_S * traj.hz)) - skip:
                pool.full.append({"ti": ti, "i0": j0, "i1": i1})
        dr = traj.keys["drift"] & on_road & np.isfinite(v)
        for i0, i1 in _runs(dr, int(round(DRIFT_MIN_S * traj.hz))):
            one_arrow = bool(np.mean(one[i0:i1]) > 0.9)
            pool.drifts.append({"ti": ti, "i0": i0, "i1": i1, "full": one_arrow,
                                "up": bool(np.mean(traj.keys["up"][i0:i1]) > 0.9)})


def find_launches(pool: Pool) -> None:
    if not np.isfinite(pool.v_plat):
        return
    for ti, traj in enumerate(pool.trajs):
        v = traj.kin["v"]
        up = traj.keys["up"]
        other_raw = traj.keys["down"] | traj.keys["left"] | traj.keys["right"] | traj.keys["drift"] \
            | traj.keys["boost"]
        # only holds of at least GAP_CLOSE_S count (single-substep key chatter does not)
        other = np.zeros(len(v), dtype=bool)
        for i0, i1 in _runs(other_raw, max(1, int(round(GAP_CLOSE_S * traj.hz)))):
            other[i0:i1] = True
        prev = np.concatenate([[False], up[:-1]])
        starts = np.flatnonzero(up & ~prev)
        for p in starts:
            if not np.isfinite(v[p]) or v[p] >= LAUNCH_START_FRAC * pool.v_plat:
                continue
            # protocol launch: Up only. The segment ends at the first other key, at Up release or
            # at 0.9 vplateau (steering or braking after that would bias dv/dt).
            q = p
            while (q < len(v) and up[q] and not other[q] and np.isfinite(v[q])
                   and v[q] < LAUNCH_END_FRAC * pool.v_plat):
                q += 1
            if q - p >= int(round(0.5 * traj.hz)):
                pool.launches.append({"ti": ti, "i0": int(p), "i1": int(q)})


def find_boosts(pool: Pool) -> None:
    if not np.isfinite(pool.v_plat):
        return
    for ti, traj in enumerate(pool.trajs):
        hz = traj.hz
        v = traj.kin["v"]
        for p in pool.boost_press[ti]:
            p05 = p + int(round(0.5 * hz))
            p10 = p + int(round(1.0 * hz))
            if p10 >= len(v) or not np.all(np.isfinite(v[p:p10 + 1])):
                pool.boosts.append({"ti": ti, "p": p, "active": False, "ratio": None, "dur": None})
                continue
            rise = v[p05] - v[p]
            active = rise > BOOST_RESP_FRAC * pool.v_plat
            if not active:
                pool.boosts.append({"ti": ti, "p": p, "active": False, "ratio": None, "dur": None})
                continue
            ratio = float(np.median(v[p + int(round(0.5 * hz)):p10 + 1])) / pool.v_plat
            j = p
            lim = 1.05 * pool.v_plat
            horizon = min(len(v), p + int(round(3.0 * hz)))
            while j < horizon and np.isfinite(v[j]) and v[j] > lim:
                j += 1
            dur = (j - p) / hz
            pool.boosts.append({"ti": ti, "p": p, "active": True, "ratio": ratio, "dur": dur})


# ------------------------------------------------------------------ estimators
def est_lap_times(pool: Pool, official: list | None) -> Estimate:
    marks = [float(m) for lg in pool.logs for m in lg.marks()]
    per_log = [lg.marks() for lg in pool.logs]
    times = []
    for mk in per_log:
        if len(mk) >= 2:
            times.extend(np.diff(mk).tolist())
    if not times:
        return refuse("lap_times", "time", "s", "fewer than 2 F9 marks")
    est = Estimate(key="lap_times", kind="time", unit="s", n=len(times), method="F9 mark differences")
    est.value = float(np.sum(times))
    est.extra["lap_times_s"] = [float(t) for t in times]
    est.notes.append("value = total time of all measured laps (s)")
    est.notes.append("lap times (s): " + ", ".join(f"{t:.2f}" for t in times))
    est.sigma = 0.15 * math.sqrt(len(times)) if len(times) else None
    if official:
        est.method = "official lap times (given)"
        if len(official) != len(times):
            est.notes.append(f"official count {len(official)} != measured {len(times)}: residual not computed")
        else:
            resid = [m - o for m, o in zip(times, official)]
            est.notes.append("residual measured - official (s): "
                             + ", ".join(f"{r:+.2f}" for r in resid))
            est.value = float(np.sum(official))
            est.sigma = 0.0
    est.ci95 = _ci(est.value, est.sigma or 0.0)
    return est


def est_lap_length(pool: Pool, max_closure: float | None, heading_ok: bool = True) -> Estimate:
    good = [lp for lp in pool.laps if lp["ok"]]
    if not good:
        return refuse("lap_length", "length", "px", "no complete lap with at least 90 percent valid frames")
    if not heading_ok:
        return refuse("lap_length", "length", "px",
                      "rotating heading does not close over the laps (more than a quarter turn off): "
                      "rotating/static choice or screenshot geometry may be wrong", len(good))
    lengths = [lp["length_px"] for lp in good
               if lp.get("length_px") is not None and math.isfinite(lp["length_px"])]
    if not lengths:
        return refuse("lap_length", "length", "px", "lap arc length could not be computed")
    if max_closure is not None:
        closures = [lp["closure_after"] for lp in good if lp.get("closure_after") is not None]
        worst = max(closures) if closures else None
        if worst is not None and worst > max_closure:
            return refuse("lap_length", "length", "px",
                          f"loop closure after correction {worst:.2f} percent > {max_closure:.1f} percent "
                          "(rotating/static choice or screenshot geometry may be wrong)", len(lengths))
    est = Estimate(key="lap_length", kind="length", unit="px", n=len(lengths),
                   method="median driven arc length between F9 marks (SG smoothed)")
    est.value = float(np.median(lengths))
    boot_sig, _, _ = bootstrap(lengths, lambda u: float(np.median(u)))
    rel_stat = (boot_sig / est.value) if (boot_sig is not None and len(lengths) >= 2) else LAP_STAT_REL_1LAP
    if len(lengths) >= 2:
        rel_stat = max(rel_stat, float(np.std(lengths, ddof=1) / np.sqrt(len(lengths)) / est.value))
    rel = math.sqrt(rel_stat ** 2 + LAP_SYS_REL ** 2)
    est.sigma = rel * est.value
    est.ci95 = _ci(est.value, est.sigma)
    est.notes.append(f"systematic racing-line term {100 * LAP_SYS_REL:.0f} percent included in sigma")
    est.notes.append("lap lengths (px): " + ", ".join(f"{x:.1f}" for x in lengths))
    return est


def est_vmax(pool: Pool) -> Estimate:
    if not pool.plateaus or not np.isfinite(pool.v_plat):
        return refuse("vmax", "speed", "px/s", "no top-speed plateau (Up only, no steer or drift for >= 2 s on a straight)")
    est = Estimate(key="vmax", kind="speed", unit="px/s", n=len(pool.plateaus),
                   method="duration-weighted median of plateau speeds (SG)")
    est.value = float(pool.v_plat)
    vals = [p["v"] for p in pool.plateaus]
    w = [p["dur"] for p in pool.plateaus]
    sig, lo, hi = bootstrap(list(zip(vals, w)), lambda u: wmedian([a for a, _ in u], [b for _, b in u]))
    est.sigma = sig if sig is not None else 0.0
    est.ci95 = _ci(est.value, est.sigma)
    est.notes.append(f"plateau spread {100 * pool.v_plat_spread:.1f} percent of the median")
    return est


def est_launch(pool: Pool) -> Estimate:
    if not np.isfinite(pool.v_plat):
        return refuse("launch", "accel", "px/s2", "no plateau to normalise the launch against")
    if not pool.launches:
        return refuse("launch", "accel", "px/s2", "no launch segment (Up from standstill, Up held to 0.9 vmax)")
    V, A, per = [], [], []
    skip = int(round(0.5 * pool.trajs[0].hz))   # SG acceleration window edge (launch start)
    for ln in pool.launches:
        traj = pool.trajs[ln["ti"]]
        sl = slice(ln["i0"] + skip, ln["i1"])
        v, a = traj.kin["v"][sl], traj.kin["a"][sl]
        m = np.isfinite(v) & np.isfinite(a)
        if m.sum() < 5:
            continue
        V.extend(v[m].tolist())
        A.extend(a[m].tolist())
        vv = traj.kin["v"]
        # the segment stops at the first sample at or above 0.9 vplateau: include that sample
        idx = np.flatnonzero(vv[ln["i0"]:min(ln["i1"] + 1, len(vv))] >= LAUNCH_END_FRAC * pool.v_plat)
        t_to = (idx[0] / traj.hz) if idx.size else None
        per.append(t_to)
    if len(V) < 10:
        return refuse("launch", "accel", "px/s2", "launch segments too short to fit", len(pool.launches))
    V, A = np.asarray(V), np.asarray(A)
    X = np.column_stack([np.ones_like(V), -V])
    coef, *_ = np.linalg.lstsq(X, A, rcond=None)
    a0, drag = float(coef[0]), float(coef[1])
    pred = X @ coef
    ss_res = float(np.sum((A - pred) ** 2))
    ss_tot = float(np.sum((A - A.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    est = Estimate(key="launch", kind="accel", unit="px/s2", n=len(pool.launches),
                   method="linear fit dv/dt = a0 - drag*v over launch segments")
    est.value = a0
    est.notes.append(f"drag (1/s) = {drag:.4f}")
    est.notes.append(f"R2 = {r2:.3f}")
    est.notes.append("t_0_to_0.9vmax (s, per launch): "
                     + ", ".join("n/a" if t is None else f"{t:.2f}" for t in per))
    if not math.isfinite(r2) or r2 < 0.8:
        est.notes.append("WARNING: launch fit R2 below 0.8")
    ts = [t for t in per if t is not None]
    # OLS standard error of the intercept (samples are autocorrelated: inflated by sqrt(3))
    dof = max(len(A) - 2, 1)
    s2 = ss_res / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    est.sigma = float(math.sqrt(cov[0, 0]) * math.sqrt(3.0))
    est.ci95 = _ci(a0, est.sigma)
    est.extra = {"drag": drag, "drag_sigma": float(math.sqrt(cov[1, 1]) * math.sqrt(3.0)),
                 "r2": r2, "t_0_to_vmax": float(np.median(ts)) if ts else None}
    return est


def est_yaw_max(pool: Pool, static: bool) -> Estimate:
    if static:
        # the icon centroid has no heading; the path tangent is too noisy at static scales
        return refuse("yaw_max", "scalefree", "rad/s",
                      "static minimap: yaw rate is not measured (no heading; path tangent unusable)")
    if not np.isfinite(pool.v_plat):
        return refuse("yaw_max", "scalefree", "rad/s", "no plateau to set the speed bins", 0)
    samples = []
    units = []
    for fs in pool.full:
        traj = pool.trajs[fs["ti"]]
        sl = slice(fs["i0"], fs["i1"])
        v = traj.kin["v"][sl]
        w = traj.kin["yaw"][sl]
        m = np.isfinite(v) & np.isfinite(w) & (v > YAW_SPEED_MIN_FRAC * pool.v_plat)
        if m.sum() >= 2:
            samples.extend(np.abs(w[m]).tolist())
            units.append((np.abs(w[m]).tolist()))
    n = len(samples)
    if n < YAW_MIN_N:
        return refuse("yaw_max", "scalefree", "rad/s",
                      f"only {n} full-steer samples above 0.4 vplateau (need {YAW_MIN_N})", n)
    value = float(np.median(samples))
    sig, lo, hi = bootstrap(units, lambda u: float(np.median([x for s in u for x in s])) if u else None)
    if sig is None:
        return refuse("yaw_max", "scalefree", "rad/s", "bootstrap failed", n)
    est = Estimate(key="yaw_max", kind="scalefree", unit="rad/s", n=n,
                   method="median |yaw rate| over full-steer samples, v > 0.4 vplateau")
    est.value, est.sigma = value, sig
    est.ci95 = _ci(value, sig)
    half_rel = Z95 * sig / value if value else float("inf")
    if static:
        est.notes.append("static minimap: yaw from path tangent is usually unreliable")
    if half_rel > YAW_CI_MAX_REL:
        return refuse("yaw_max", "scalefree", "rad/s",
                      f"95 percent CI half-width {100 * half_rel:.1f} percent > {100 * YAW_CI_MAX_REL:.0f} percent",
                      n)
    return est


def est_yaw_vs_speed(pool: Pool) -> Estimate:
    if not np.isfinite(pool.v_plat):
        return refuse("yaw_vs_speed", "scalefree", "rad/s", "no plateau to set the speed bins")
    bins = [[] for _ in range(len(SPEED_BINS) - 1)]
    for fs in pool.full:
        traj = pool.trajs[fs["ti"]]
        sl = slice(fs["i0"], fs["i1"])
        v = traj.kin["v"][sl]
        w = np.abs(traj.kin["yaw"][sl])
        for k in range(len(bins)):
            m = np.isfinite(v) & np.isfinite(w) & (v >= SPEED_BINS[k] * pool.v_plat) \
                & (v < SPEED_BINS[k + 1] * pool.v_plat)
            bins[k].extend(w[m].tolist())
    med = [float(np.median(b)) if len(b) >= 5 else None for b in bins]
    counts = [len(b) for b in bins]
    est = Estimate(key="yaw_vs_speed", kind="scalefree", unit="rad/s",
                   n=int(sum(counts)), method="per speed-bin medians of |yaw rate| at full steer")
    est.value = None
    est.notes.append("bins (fraction of plateau): " + ", ".join(
        f"[{SPEED_BINS[k]:.2f},{min(SPEED_BINS[k + 1], 1.0):.2f}): "
        + ("n/a" if med[k] is None else f"{med[k]:.3f} rad/s (n={counts[k]})") for k in range(len(bins))))
    vals = [m for m in med if m is not None]
    if len(vals) >= 2:
        spread = (max(vals) - min(vals)) / max(vals)
        est.notes.append(f"bin spread {100 * spread:.1f} percent")
        if spread > 0.2:
            est.notes.append("model_mismatch: yaw rate depends on speed by more than 20 percent")
    est.extra = {"bins": med, "counts": counts}
    if not vals:
        est.status = "not_identifiable"
        est.reason = "fewer than 5 full-steer samples in every speed bin"
    return est


def est_drift_ratio(pool: Pool) -> Estimate:
    if not np.isfinite(pool.v_plat):
        return refuse("drift_yaw_ratio", "scalefree", "ratio", "no plateau to set the speed bins")
    dsegs = [d for d in pool.drifts if d["full"]]
    if len(dsegs) < 5:
        return refuse("drift_yaw_ratio", "scalefree", "ratio",
                      f"only {len(dsegs)} full-steer drift segments (need 5)", len(dsegs))
    grip = [[] for _ in range(len(SPEED_BINS) - 1)]
    drift = [[] for _ in range(len(SPEED_BINS) - 1)]

    def fill(store, segs):
        for s in segs:
            traj = pool.trajs[s["ti"]]
            sl = slice(s["i0"], s["i1"])
            v = traj.kin["v"][sl]
            w = np.abs(traj.kin["yaw"][sl])
            for k in range(len(store)):
                m = np.isfinite(v) & np.isfinite(w) & (v >= SPEED_BINS[k] * pool.v_plat) \
                    & (v < SPEED_BINS[k + 1] * pool.v_plat)
                store[k].extend(w[m].tolist())
    fill(drift, dsegs)
    fill(grip, [f for f in pool.full])
    ratios, weights = [], []
    for k in range(len(grip)):
        if len(grip[k]) >= 5 and len(drift[k]) >= 5:
            ratios.append(float(np.median(drift[k]) / np.median(grip[k])))
            weights.append(len(drift[k]))
    if not ratios:
        return refuse("drift_yaw_ratio", "scalefree", "ratio",
                      "no matched speed bin with >= 5 drift and grip samples", len(dsegs))
    value = wmedian(ratios, weights)
    est = Estimate(key="drift_yaw_ratio", kind="scalefree", unit="ratio", n=len(dsegs),
                   method="median |yaw| in drift / grip, matched speed bins, full steer only")
    est.value = value
    est.sigma = float(np.std(ratios)) / math.sqrt(len(ratios)) if len(ratios) > 1 else 0.1 * value
    est.ci95 = _ci(value, est.sigma)
    est.notes.append(f"matched bins used: {len(ratios)}")
    return est


def est_drift_dvdt(pool: Pool) -> Estimate:
    segs = [d for d in pool.drifts if d["up"]]
    if len(segs) < 5:
        return refuse("drift_dvdt", "accel", "px/s2", f"only {len(segs)} drift segments with Up (need 5)", len(segs))
    vals = []
    for s in segs:
        traj = pool.trajs[s["ti"]]
        a = traj.kin["a"][s["i0"]:s["i1"]]
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(float(np.mean(a)))
    if len(vals) < 5:
        return refuse("drift_dvdt", "accel", "px/s2", "too few usable drift segments", len(vals))
    est = Estimate(key="drift_dvdt", kind="accel", unit="px/s2", n=len(vals),
                   method="mean dv/dt during drift with Up held (empirical, not mapped to a param)")
    est.value = float(np.mean(vals))
    sig, _, _ = bootstrap([[x] for x in vals], lambda u: float(np.mean([x[0] for x in u])))
    est.sigma = sig if sig is not None else 0.0
    est.ci95 = _ci(est.value, est.sigma)
    return est


def est_boost(pool: Pool) -> tuple[Estimate, Estimate]:
    act = [b for b in pool.boosts if b["active"]]
    if not np.isfinite(pool.v_plat):
        r = refuse("boost_plateau_ratio", "scalefree", "ratio", "no plateau")
        return r, refuse("boost_duration", "time", "s", "no plateau")
    if len(act) < BOOST_MIN_N:
        r = refuse("boost_plateau_ratio", "scalefree", "ratio",
                   f"{len(act)} boost activations with a speed response (need {BOOST_MIN_N})", len(act))
        d = refuse("boost_duration", "time", "s", "as above", len(act))
        return r, d
    ratios = [b["ratio"] for b in act]
    durs = [b["dur"] for b in act]
    r = Estimate(key="boost_plateau_ratio", kind="scalefree", unit="ratio", n=len(act),
                 method="median speed 0.5-1.0 s after press / plateau speed")
    r.value = float(np.median(ratios))
    sig, _, _ = bootstrap([[x] for x in ratios], lambda u: float(np.median([x[0] for x in u])))
    r.sigma = sig if sig is not None else 0.0
    r.ci95 = _ci(r.value, r.sigma)
    d = Estimate(key="boost_duration", kind="time", unit="s", n=len(act),
                 method="time speed stays above 1.05 vplateau after the press")
    d.value = float(np.median(durs))
    sig, _, _ = bootstrap([[x] for x in durs], lambda u: float(np.median([x[0] for x in u])))
    d.sigma = sig if sig is not None else 0.0
    d.ci95 = _ci(d.value, d.sigma)
    return r, d


def est_key_lag(trajs: list) -> Estimate:
    corr = [t.key_lag_corr for t in trajs]
    lags = [t.key_lag_s for t in trajs]
    if any(c is None or c < 0.3 for c in corr):
        return Estimate(key="key_lag_s", kind="time", unit="s", status="not_identifiable",
                        reason="cross-correlation peak below 0.3 (or static mode)",
                        n=len(trajs), notes=[f"corr {corr}"])
    est = Estimate(key="key_lag_s", kind="time", unit="s", n=len(trajs),
                   method="argmax of cross-correlation of (right - left) with yaw rate, 0-0.4 s")
    est.value = float(np.median(lags))
    est.sigma = 0.05
    est.ci95 = _ci(est.value, est.sigma)
    return est


def est_minimap_width(pool: Pool) -> Estimate:
    ws = [p["width"] for p in pool.plateaus if np.isfinite(p["width"])]
    est = Estimate(key="minimap_width", kind="length", unit="px", status="px_only_not_road_width",
                   reason="minimap stroke width is not the road width; not written to the track by default",
                   n=len(ws), method="median width_px on plateau segments")
    est.value = float(np.median(ws)) if ws else None
    return est
