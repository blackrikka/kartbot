"""Track geometry: centreline resampling, edges, projection, raycasting.

Tracks are "forbid" (default: a simple loop, no self-crossings) or "overpass" (opt-in: the
centreline crosses itself at one or more junctions, like a road passing over another). In
overpass mode the sim keeps the two passes apart: a kart only sees the pass it is on, and
projection is windowed around the previous index so it never jumps to the other pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kartbot.types import RAY_MAX

_HINT_OFFSETS = np.arange(-30, 31)
_HINT_HALF = 30
_CR_SAMPLES_PER_SEG = 50
CROSSING_MODES = ("forbid", "overpass")
MIN_CROSSING_DEG = 25.0


def _catmull_rom_closed(cp: np.ndarray, samples: int = _CR_SAMPLES_PER_SEG) -> np.ndarray:
    """Dense uniform Catmull-Rom curve through a closed loop of control points.

    Returns (M*samples + 1, 2) points; the last point equals the first.
    """
    p0 = np.roll(cp, 1, axis=0)
    p1 = cp
    p2 = np.roll(cp, -1, axis=0)
    p3 = np.roll(cp, -2, axis=0)
    t = np.arange(samples, dtype=float) / samples  # (S,)
    t = t[None, :, None]                            # (1, S, 1)
    t2 = t * t
    t3 = t2 * t
    a = 2.0 * p1[:, None, :]
    b = (-p0 + p2)[:, None, :] * t
    c = (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[:, None, :] * t2
    d = (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[:, None, :] * t3
    seg = 0.5 * (a + b + c + d)                     # (M, S, 2)
    dense = seg.reshape(-1, 2)
    return np.vstack([dense, dense[:1]])


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _segment_crossings(c: np.ndarray) -> list[tuple[int, int, float]]:
    """Proper intersections between non-adjacent segments of the closed polyline c.

    Segment i runs from sample i to i+1. Returns (i, j, angle_deg) with i < j, ordered by i;
    the angle is the acute angle between the two segment directions.
    """
    k = len(c)
    a = c
    b = np.roll(c, -1, axis=0)
    out: list[tuple[int, int, float]] = []
    for i in range(k):
        js = np.arange(i + 2, k)
        if i == 0:
            js = js[js != k - 1]
        if js.size == 0:
            continue
        r = b[i] - a[i]
        s = b[js] - a[js]
        qp = a[js] - a[i]
        denom = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(denom) > 1e-12
        safe = np.where(ok, denom, 1.0)
        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / safe
        u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / safe
        hit = ok & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
        nr = float(np.hypot(*r))
        for j in js[hit]:
            sj = s[np.searchsorted(js, j)]
            cosang = abs(float(r @ sj)) / (nr * float(np.hypot(*sj)) + 1e-300)
            ang = math.degrees(math.acos(min(1.0, cosang)))
            out.append((i, int(j), ang))
    return out


def _arc_dist(idx, centre: int, k: int):
    """Circular distance in samples between index arrays idx and a scalar centre."""
    d = (np.asarray(idx) - centre) % k
    return np.minimum(d, k - d)


@dataclass
class Track:
    """Closed track centred on a Catmull-Rom curve through control_points.

    control_points are re-oriented counter-clockwise on construction. The
    centreline is resampled at (approximately) 1 m spacing. Lateral offset is
    positive to the left of the direction of travel.

    crossing="overpass" allows the centreline to cross itself. Each crossing is stored in
    `crossings` as (under_idx, bridge_idx, angle_deg), ordered by the first pass index; the
    bridge pass is the one whose arc fraction is closest to bridges[c] (default: the pass with
    the larger arc position). Samples within a crossing's zone radius of the bridge pass form
    `zone_mask`/`layer`; the bridge zone is hidden from a kart on the under pass and vice versa.
    """

    name: str
    control_points: np.ndarray
    width: float = 14.0
    boost_pads: list[tuple[float, float]] = field(default_factory=list)
    crossing: str = "forbid"
    bridges: list[float] | None = None

    # derived in __post_init__
    centerline: np.ndarray = field(init=False, repr=False)
    tangents: np.ndarray = field(init=False, repr=False)
    normals: np.ndarray = field(init=False, repr=False)
    s: np.ndarray = field(init=False, repr=False)
    length: float = field(init=False)
    ds: float = field(init=False)
    left_edge: np.ndarray = field(init=False, repr=False)
    right_edge: np.ndarray = field(init=False, repr=False)
    crossings: list[tuple[int, int, float]] = field(init=False, repr=False)
    zone_mask: np.ndarray = field(init=False, repr=False)
    layer: np.ndarray = field(init=False, repr=False)
    _xzones: list = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.crossing not in CROSSING_MODES:
            raise ValueError(f"crossing must be one of {CROSSING_MODES}, got {self.crossing!r}")
        cp = np.asarray(self.control_points, dtype=float)
        if cp.ndim != 2 or cp.shape[1] != 2 or len(cp) < 4:
            raise ValueError("control_points must be (M, 2) with M >= 4")
        area2 = np.sum(cp[:, 0] * np.roll(cp[:, 1], -1) - np.roll(cp[:, 0], -1) * cp[:, 1])
        if area2 < 0:
            cp = cp[::-1].copy()
        self.control_points = cp

        dense = _catmull_rom_closed(cp)
        seg_len = np.hypot(*np.diff(dense, axis=0).T)
        dense_s = np.concatenate([[0.0], np.cumsum(seg_len)])
        length = float(dense_s[-1])
        k = max(8, int(round(length)))
        s_grid = np.linspace(0.0, length, k, endpoint=False)
        centre = np.column_stack([
            np.interp(s_grid, dense_s, dense[:, 0]),
            np.interp(s_grid, dense_s, dense[:, 1]),
        ])
        tang = np.roll(centre, -1, axis=0) - np.roll(centre, 1, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        normals = np.column_stack([-tang[:, 1], tang[:, 0]])
        half = self.width / 2.0

        self.centerline = centre
        self.tangents = tang
        self.normals = normals
        self.s = s_grid
        self.length = length
        self.ds = length / k
        self.left_edge = centre + half * normals
        self.right_edge = centre - half * normals

        self.crossings = []
        self._xzones = []
        self.zone_mask = np.zeros(k, dtype=bool)
        self.layer = np.zeros(k, dtype=np.int8)
        if self.crossing == "overpass":
            self._setup_crossings()
        elif self.bridges is not None:
            raise ValueError("bridges given but crossing is 'forbid'")

    # ----------------------------------------------------------- crossings
    def _setup_crossings(self) -> None:
        c = self.centerline
        k = len(c)
        w = self.width
        found = _segment_crossings(c)
        if self.bridges is not None and len(self.bridges) != len(found):
            raise ValueError(f"bridges must give one fraction per crossing "
                             f"({len(found)} found, {len(self.bridges)} given)")
        xzones = []
        for n, (i, j, ang) in enumerate(found):
            if ang < MIN_CROSSING_DEG:
                raise ValueError(f"crossing near sample {i} is too shallow ({ang:.1f} deg, "
                                 f"need >= {MIN_CROSSING_DEG:.0f}): the passes run together")
            if self.bridges is None:
                under, bridge = i, j                       # bridge = larger arc position
            else:
                target = (float(self.bridges[n]) % 1.0) * k
                near_i = _arc_dist(np.array([int(round(target))]), i, k)[0]
                near_j = _arc_dist(np.array([int(round(target))]), j, k)[0]
                under, bridge = (j, i) if near_i <= near_j else (i, j)
            r_z = math.ceil(((w / 2.0) / math.sin(math.radians(ang)) + w / 2.0 + 2.0)
                            / self.ds)
            gap = min((bridge - under) % k, (under - bridge) % k)
            need = 2 * r_z + 2 * _HINT_HALF + 4
            if gap < need:
                raise ValueError(f"crossing near sample {under}: the passes are only "
                                 f"{gap * self.ds:.0f} m apart along the road, need "
                                 f"{need * self.ds:.0f} m (ear too short for this width)")
            idx = np.arange(k)
            za = _arc_dist(idx, under, k) <= r_z
            zb = _arc_dist(idx, bridge, k) <= r_z
            xzones.append((under, bridge, ang, za, zb))

        union = np.zeros(k, dtype=int)
        for _, _, _, za, zb in xzones:
            union += za.astype(int) + zb.astype(int)
        if np.any(union > 1):
            raise ValueError("crossing zones overlap each other: crossings are too close")
        zone = union > 0
        start_dist = _arc_dist(np.arange(k), 0, k)
        if np.any(zone & (start_dist <= math.ceil(w / self.ds))):
            raise ValueError("start sample is within one road width of a crossing zone")

        idx = np.arange(k)
        for under, bridge, ang, za, zb in xzones:
            self.crossings.append((int(under), int(bridge), float(ang)))
            near_under = _arc_dist(idx, under, k) <= _arc_dist(idx, bridge, k)
            self._xzones.append((za, zb, near_under))
            self.layer[zb] = 1
        self.zone_mask = zone

    def hidden_for(self, idx: int) -> np.ndarray:
        """(K,) bool: samples of the other pass that a kart at sample idx must not see."""
        k = len(self.centerline)
        hid = np.zeros(k, dtype=bool)
        for za, zb, near_under in self._xzones:
            hid |= zb if near_under[idx] else za
        return hid

    def zone_overlap(self, s0: float, s1: float) -> bool:
        """True if the arc from s0 to s1 (metres, may wrap) touches a crossing zone."""
        if not self.crossings:
            return False
        k = len(self.centerline)
        i0 = int(math.floor((s0 / self.ds)))
        i1 = int(math.ceil((s1 / self.ds)))
        idx = np.arange(i0, i1 + 1) % k
        return bool(self.zone_mask[idx].any())

    @property
    def n_points(self) -> int:
        return len(self.centerline)

    def project(self, p, hint_idx: int | None = None) -> tuple[int, float, float]:
        """Nearest centreline sample to p.

        Returns (idx, s, signed_lateral). With hint_idx, only indices within
        +-30 of the hint are searched (contiguous along the arc, so on an overpass the window
        cannot reach the other pass). s is wrapped to [0, length).
        """
        p = np.asarray(p, dtype=float)
        c = self.centerline
        if hint_idx is None:
            d2 = np.einsum("ij,ij->i", c - p, c - p)
            idx = int(np.argmin(d2))
        else:
            cand = (int(hint_idx) + _HINT_OFFSETS) % len(c)
            diff = c[cand] - p
            d2 = np.einsum("ij,ij->i", diff, diff)
            idx = int(cand[int(np.argmin(d2))])
        rel = p - c[idx]
        u = float(rel @ self.tangents[idx])
        lat = float(rel @ self.normals[idx])
        s = (float(self.s[idx]) + u) % self.length
        return idx, s, lat

    def raycast(self, origin, angles, idx: int | None = None) -> np.ndarray:
        """Distances from origin along absolute world angles (rad) to the nearest edge.

        Vectorised over rays and over all edge segments within range of the
        origin. Distances are capped at RAY_MAX. On an overpass, pass idx (the kart's sample)
        so the other pass's edges are ignored.
        """
        o = np.asarray(origin, dtype=float)
        ang = np.asarray(angles, dtype=float).reshape(-1)
        k = len(self.centerline)
        reach = RAY_MAX + self.width / 2.0 + 2.0
        d2 = np.einsum("ij,ij->i", self.centerline - o, self.centerline - o)
        sel = np.nonzero(d2 < reach * reach)[0]
        if idx is not None and self.crossings:
            hid = self.hidden_for(int(idx))
            sel = sel[~(hid[sel] | hid[(sel + 1) % k])]
        if sel.size == 0:
            return np.full(ang.shape, RAY_MAX)
        nxt = (sel + 1) % k
        p0 = np.vstack([self.left_edge[sel], self.right_edge[sel]])
        p1 = np.vstack([self.left_edge[nxt], self.right_edge[nxt]])
        e = p1 - p0                                     # (S, 2)
        d = np.column_stack([np.cos(ang), np.sin(ang)])  # (N, 2)
        denom = _cross2(d[:, None, :], e[None, :, :])    # (N, S)
        w = p0 - o                                       # (S, 2)
        t_num = _cross2(w, e)[None, :]                   # (1, S)
        u_num = _cross2(w[None, :, :], d[:, None, :])    # (N, S)
        ok = np.abs(denom) > 1e-12
        safe = np.where(ok, denom, 1.0)
        t = t_num / safe
        u = u_num / safe
        hit = ok & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t_hit = np.where(hit, t, np.inf).min(axis=1)
        return np.minimum(t_hit, RAY_MAX)

    def _interp_index(self, s: float) -> tuple[int, int, float]:
        f = (float(s) % self.length) / self.ds
        i0 = int(f)
        a = f - i0
        n = len(self.centerline)
        return i0 % n, (i0 + 1) % n, a

    def point_at(self, s: float) -> np.ndarray:
        i0, i1, a = self._interp_index(s)
        c = self.centerline
        return c[i0] * (1.0 - a) + c[i1] * a

    def tangent_at(self, s: float) -> np.ndarray:
        i0, i1, a = self._interp_index(s)
        t = self.tangents[i0] * (1.0 - a) + self.tangents[i1] * a
        return t / np.linalg.norm(t)
