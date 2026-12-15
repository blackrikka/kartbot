"""Track geometry: centreline resampling, edges, projection, raycasting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kartbot.types import RAY_MAX

_HINT_OFFSETS = np.arange(-30, 31)
_CR_SAMPLES_PER_SEG = 50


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


@dataclass
class Track:
    """Closed track centred on a Catmull-Rom curve through control_points.

    control_points are re-oriented counter-clockwise on construction. The
    centreline is resampled at (approximately) 1 m spacing. Lateral offset is
    positive to the left of the direction of travel.
    """

    name: str
    control_points: np.ndarray
    width: float = 14.0
    boost_pads: list[tuple[float, float]] = field(default_factory=list)

    # derived in __post_init__
    centerline: np.ndarray = field(init=False, repr=False)
    tangents: np.ndarray = field(init=False, repr=False)
    normals: np.ndarray = field(init=False, repr=False)
    s: np.ndarray = field(init=False, repr=False)
    length: float = field(init=False)
    ds: float = field(init=False)
    left_edge: np.ndarray = field(init=False, repr=False)
    right_edge: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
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

    @property
    def n_points(self) -> int:
        return len(self.centerline)

    def project(self, p, hint_idx: int | None = None) -> tuple[int, float, float]:
        """Nearest centreline sample to p.

        Returns (idx, s, signed_lateral). With hint_idx, only indices within
        +-30 of the hint are searched. s is wrapped to [0, length).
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

    def raycast(self, origin, angles) -> np.ndarray:
        """Distances from origin along absolute world angles (rad) to the nearest edge.

        Vectorised over rays and over all edge segments within range of the
        origin. Distances are capped at RAY_MAX.
        """
        o = np.asarray(origin, dtype=float)
        ang = np.asarray(angles, dtype=float).reshape(-1)
        k = len(self.centerline)
        reach = RAY_MAX + self.width / 2.0 + 2.0
        d2 = np.einsum("ij,ij->i", self.centerline - o, self.centerline - o)
        sel = np.nonzero(d2 < reach * reach)[0]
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
