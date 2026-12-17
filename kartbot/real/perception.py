"""UNTESTED against the real game: pure-numpy perception from a top-down minimap frame.

Nothing here captures the screen or touches a game process. Every function takes arrays, so
the code is unit-tested only on synthetic images rasterised from simulated tracks.

Conventions (shared by every function in this module):
  * frames are (H, W, 3) uint8 RGB, top-down.
  * continuous pixel coordinates (u, v): u = column, v = row. Pixel (row r, col c) covers
    [c, c+1) x [r, r+1).
  * world metres: +x maps to +u (right on screen), +y maps to -v (up on screen).
  * heading_rad is a world heading (0 = +x, pi/2 = +y = up). A rotating minimap that keeps the
    kart pointing up is described by heading_rad = pi/2.
  * origin_px = (u, v) of the kart on the frame.
  * the kart frame is x forward, y left, in metres, relative to the kart.

AHEAD_DISTS and RAY_ANGLES_REL duplicate kartbot.env on purpose so this package does not need
the simulator; tests/test_perception.py checks they stay equal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kartbot.types import N_RAYS, RAY_MAX, Observation

AHEAD_DISTS = np.array([5.0, 10.0, 15.0, 25.0, 35.0])
RAY_ANGLES_REL = np.linspace(-np.pi / 2, np.pi / 2, N_RAYS)
LATERAL_MAX_M = 20.0     # lateral edge search range, metres
MARCH_STEP_PX = 0.5      # sub-pixel step for ray marching
TRACE_STEP_M = 1.0       # step of the centreline tracer, metres


# ------------------------------------------------------------------ colour
def rgb_to_hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB uint8 (H, W, 3) -> hue in degrees [0, 360), saturation and value in [0, 1]."""
    rgb = np.asarray(img, dtype=np.float64)[..., :3] / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    c = mx - mn
    safe_c = np.where(c > 0, c, 1.0)
    h = np.zeros_like(mx)
    h = np.where((mx == r) & (c > 0), np.mod((g - b) / safe_c, 6.0), h)
    h = np.where((mx == g) & (c > 0), (b - r) / safe_c + 2.0, h)
    h = np.where((mx == b) & (c > 0), (r - g) / safe_c + 4.0, h)
    hue = (60.0 * h) % 360.0
    sat = np.where(mx > 0, c / np.where(mx > 0, mx, 1.0), 0.0)
    return hue, sat, mx


def road_mask_from_rgb(img: np.ndarray, hsv_lo, hsv_hi) -> np.ndarray:
    """Boolean road mask. hsv_lo / hsv_hi = (hue deg, sat, val); a hue range with lo > hi wraps."""
    hue, sat, val = rgb_to_hsv(img)
    lo = np.asarray(hsv_lo, dtype=float)
    hi = np.asarray(hsv_hi, dtype=float)
    if lo[0] <= hi[0]:
        hue_ok = (hue >= lo[0]) & (hue <= hi[0])
    else:  # wrap-around, e.g. red: 340..20
        hue_ok = (hue >= lo[0]) | (hue <= hi[0])
    return hue_ok & (sat >= lo[1]) & (sat <= hi[1]) & (val >= lo[2]) & (val <= hi[2])


# ------------------------------------------------------------- geometry
def _world_dir_to_px(d: np.ndarray) -> np.ndarray:
    """World direction (dx, dy) -> pixel direction (du, dv)."""
    return np.array([d[0], -d[1]], dtype=float)


def _kart_vec_to_world(v: np.ndarray, heading_rad: float) -> np.ndarray:
    c, s = math.cos(heading_rad), math.sin(heading_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]], dtype=float)


def march_distances(mask: np.ndarray, origin_px, dirs_px: np.ndarray, px_per_m: float,
                    max_m: float) -> np.ndarray:
    """Distance in metres from origin_px along each unit pixel direction until a non-road pixel.

    Samples every MARCH_STEP_PX pixels. Off-image samples count as non-road. Returns max_m
    when no edge is found within max_m. Returns 0 when the origin itself is off-road.
    """
    mask = np.asarray(mask, dtype=bool)
    H, W = mask.shape
    dirs = np.asarray(dirs_px, dtype=float).reshape(-1, 2)
    n_steps = int(math.ceil(max_m * px_per_m / MARCH_STEP_PX)) + 1
    t = np.arange(n_steps) * MARCH_STEP_PX                       # (S,) pixels
    u = origin_px[0] + dirs[:, 0:1] * t                          # (N, S)
    v = origin_px[1] + dirs[:, 1:2] * t
    cols = np.floor(u).astype(np.int64)
    rows = np.floor(v).astype(np.int64)
    inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    on_road = mask[np.clip(rows, 0, H - 1), np.clip(cols, 0, W - 1)] & inside
    off = ~on_road
    first = np.where(off.any(axis=1), off.argmax(axis=1), n_steps - 1)
    return np.minimum(t[first] / px_per_m, max_m)


def rays_from_mask(mask: np.ndarray, origin_px, heading_rad: float, px_per_m: float,
                   max_m: float = RAY_MAX) -> np.ndarray:
    """(N_RAYS,) distances in metres to the road edge, angles linspace(-90, 90) deg from heading.

    Same ray layout as kartbot.env (RAY_ANGLES_REL). Caller normalises by RAY_MAX if needed.
    """
    angles = heading_rad + RAY_ANGLES_REL
    dirs = np.column_stack([np.cos(angles), -np.sin(angles)])   # pixel dirs
    return march_distances(mask, origin_px, dirs, px_per_m, max_m)


def lateral_from_mask(mask: np.ndarray, origin_px, heading_rad: float, px_per_m: float,
                      max_m: float = LATERAL_MAX_M) -> tuple[float, float]:
    """Distances (left, right) in metres from the kart to the road edges, perpendicular."""
    left = _kart_vec_to_world(np.array([0.0, 1.0]), heading_rad)
    right = -left
    dirs = np.vstack([_world_dir_to_px(left), _world_dir_to_px(right)])
    d = march_distances(mask, origin_px, dirs, px_per_m, max_m)
    return float(d[0]), float(d[1])


def _kart_point_px(k: np.ndarray, origin_px, heading_rad: float, px_per_m: float) -> np.ndarray:
    w = _kart_vec_to_world(k, heading_rad)
    return np.asarray(origin_px, dtype=float) + px_per_m * _world_dir_to_px(w)


def centerline_from_mask(mask: np.ndarray, origin_px, heading_rad: float, px_per_m: float,
                         dists=AHEAD_DISTS) -> np.ndarray:
    """Centreline points at the given arc distances ahead, kart frame (x forward, y left), metres.

    Walks the road forward from the kart in TRACE_STEP_M steps. At each step the road is
    re-centred laterally using the left and right edge distances, then the walk advances along
    the chord direction. Arc distance counts from the first centred point, which is the kart's
    projection onto the centreline. Returns zeros when the kart is off-road.

    Approximation: on tight bends the lateral centring lags, so the points are coarse there.
    """
    dists = np.asarray(dists, dtype=float)
    n_steps = int(math.ceil(float(dists.max()) / TRACE_STEP_M)) + 6
    pos = np.zeros(2)
    tangent = np.array([1.0, 0.0])
    pts: list[np.ndarray] = []
    for _ in range(n_steps):
        normal = np.array([-tangent[1], tangent[0]])
        l_m, r_m = _edges_at_kart_point(mask, origin_px, heading_rad, px_per_m, pos, normal)
        if l_m + r_m <= 1e-6:
            break
        centre = pos + normal * (l_m - r_m) / 2.0
        if pts:
            chord = centre - pts[-1]
            norm = float(np.hypot(*chord))
            if norm > 1e-6:
                tangent = chord / norm
        pts.append(centre)
        pos = centre + tangent * TRACE_STEP_M
    if len(pts) < 2:
        return np.zeros((len(dists), 2))
    P = np.asarray(pts)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    out = np.column_stack([np.interp(dists, arc, P[:, 0]), np.interp(dists, arc, P[:, 1])])
    return out


def _edges_at_kart_point(mask, origin_px, heading_rad, px_per_m, pos_k, normal_k):
    """Edge distances (+normal, -normal) from a kart-frame point pos_k along normal_k."""
    p_px = _kart_point_px(pos_k, origin_px, heading_rad, px_per_m)
    n_w = _kart_vec_to_world(normal_k, heading_rad)
    dirs = np.vstack([_world_dir_to_px(n_w), _world_dir_to_px(-n_w)])
    d = march_distances(mask, p_px, dirs, px_per_m, LATERAL_MAX_M)
    return float(d[0]), float(d[1])


def cross_power(prev: np.ndarray, cur: np.ndarray, whiten: bool = True) -> np.ndarray:
    """Hann-windowed cross-power spectrum fb * conj(fa) of two equal-shape arrays.

    whiten=True divides by |.| (phase correlation): its inverse FFT is the phase-correlation
    surface and its phase carries the sub-pixel shift. whiten=False keeps the amplitude
    (plain windowed cross-correlation), which is a sharper matched filter for angle search.
    """
    a = np.asarray(prev, dtype=float)
    b = np.asarray(cur, dtype=float)
    if a.shape != b.shape:
        raise ValueError("frames must have the same shape")
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    if not whiten:
        return cross
    return cross / np.maximum(np.abs(cross), 1e-12)


def corr_from_power(cross: np.ndarray):
    """(peak, dr, dc, corr) from a cross-power spectrum (see cross_power)."""
    corr = np.fft.ifft2(cross).real
    flat = int(np.argmax(corr))
    r, c = np.unravel_index(flat, corr.shape)
    h, w = corr.shape
    if r > h // 2:
        r -= h
    if c > w // 2:
        c -= w
    return float(corr.flat[flat]), float(r), float(c), corr


def phase_corr(prev: np.ndarray, cur: np.ndarray):
    """Hann-windowed phase correlation of two equal-shape 2-D arrays.

    Returns (peak, dr, dc, corr): peak = the correlation maximum, (dr, dc) = the integer
    wrapped shift (cur ~ roll(prev, (dr, dc))), corr = the full correlation surface.
    """
    return corr_from_power(cross_power(prev, cur))


def estimate_shift(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    """Integer translation (drow, dcol) such that cur ~ roll(prev, (drow, dcol)).

    Phase correlation on a Hann-windowed pair of 2-D arrays (e.g. road masks or greyscale).
    Used for speed: the map translation per frame, divided by px_per_m and dt, is an
    approximate speed. Rotation of the minimap is not modelled.
    """
    _, dr, dc, _ = phase_corr(prev, cur)
    return dr, dc


# ------------------------------------------------------------ observation
DEFAULT_MARKER_RADIUS_PX = 4.0
RING_WIDTH_PX = 2.0      # the on-road test looks at pixels in (R, R + RING_WIDTH_PX]
ON_ROAD_MIN_FRAC = 0.5   # share of road pixels in the ring needed to call the kart on-road


@dataclass(frozen=True)
class PerceptionConfig:
    hsv_road_lo: tuple[float, float, float]
    hsv_road_hi: tuple[float, float, float]
    kart_px: tuple[float, float]          # (u, v) of the kart on the frame
    px_per_m: float
    kart_heading_rad: float = math.pi / 2  # rotating minimap: kart points up
    # The kart icon is not road-coloured. A disk of this radius around kart_px is treated as
    # road for ray marching, and is ignored by the speed estimate and by road_frac.
    kart_marker_radius_px: float = DEFAULT_MARKER_RADIUS_PX

    @classmethod
    def from_dict(cls, d: dict) -> "PerceptionConfig":
        return cls(
            hsv_road_lo=tuple(float(x) for x in d["hsv_road_lo"]),
            hsv_road_hi=tuple(float(x) for x in d["hsv_road_hi"]),
            kart_px=tuple(float(x) for x in d["kart_px"]),
            px_per_m=float(d["px_per_m"]),
            kart_heading_rad=float(d.get("kart_heading_rad", math.pi / 2)),
            kart_marker_radius_px=float(d.get("kart_marker_radius_px", DEFAULT_MARKER_RADIUS_PX)),
        )

    def to_dict(self) -> dict:
        """JSON-ready dict that from_dict() reads back to an equal config."""
        return {
            "hsv_road_lo": [float(x) for x in self.hsv_road_lo],
            "hsv_road_hi": [float(x) for x in self.hsv_road_hi],
            "kart_px": [float(x) for x in self.kart_px],
            "px_per_m": float(self.px_per_m),
            "kart_heading_rad": float(self.kart_heading_rad),
            "kart_marker_radius_px": float(self.kart_marker_radius_px),
        }


# ------------------------------------------------------------ kart marker
def marker_disk(shape: tuple[int, int], cfg: PerceptionConfig) -> np.ndarray:
    """Boolean (H, W) mask of the pixels whose centre lies within the kart marker radius."""
    return _disk(shape, cfg.kart_px, cfg.kart_marker_radius_px)


def _disk(shape, centre, radius: float) -> np.ndarray:
    H, W = shape[0], shape[1]
    rows, cols = np.mgrid[0:H, 0:W]
    du = cols + 0.5 - centre[0]
    dv = rows + 0.5 - centre[1]
    return du * du + dv * dv <= radius * radius


def with_marker_as_road(mask: np.ndarray, cfg: PerceptionConfig) -> np.ndarray:
    """Road mask with the kart marker disk forced to road. Used for ray marching."""
    mask = np.asarray(mask, dtype=bool)
    return mask | marker_disk(mask.shape, cfg)


def mask_without_marker(mask: np.ndarray, cfg: PerceptionConfig) -> np.ndarray:
    """Road mask with the kart marker disk removed. Used for the speed estimate, because a
    static icon would otherwise pull the estimated map translation toward zero."""
    mask = np.asarray(mask, dtype=bool)
    return mask & ~marker_disk(mask.shape, cfg)


def frame_signals(mask: np.ndarray, cfg: PerceptionConfig) -> tuple[bool, float]:
    """(on_road, road_frac) from a raw road mask.

    on_road: the ring just outside the kart marker is mostly road. An off-road kart still gets
    lateral_offset 0 from obs_from_frame, so this is the signal the watchdog needs.
    road_frac: share of road pixels in the frame, ignoring the marker disk.
    """
    mask = np.asarray(mask, dtype=bool)
    disk = marker_disk(mask.shape, cfg)
    r = cfg.kart_marker_radius_px
    rows, cols = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    d2 = (cols + 0.5 - cfg.kart_px[0]) ** 2 + (rows + 0.5 - cfg.kart_px[1]) ** 2
    ring = (d2 > r * r) & (d2 <= (r + RING_WIDTH_PX) ** 2)
    if ring.any():
        on_road = float(mask[ring].mean()) >= ON_ROAD_MIN_FRAC
    else:
        on_road = False
    free = ~disk
    n_free = int(free.sum())
    road_frac = float((mask & free).sum()) / n_free if n_free else 0.0
    return bool(on_road), road_frac


def obs_from_frame(frame: np.ndarray, cfg: PerceptionConfig, speed: float,
                   drift_charge: float = 0.0, boost_active: bool = False,
                   mask: np.ndarray | None = None) -> Observation:
    """Build an Observation from one RGB frame.

    Not observable from the minimap and so fixed here: drift_charge and boost_active are passed
    in by the caller (the real adapter sends 0 and False). speed comes from the caller.
    heading_error is approximated from the centreline point 5 m ahead, because the kart is
    always aligned with the frame's "up" direction. lateral_offset = (R - L) / (R + L) from the
    measured edge distances, which is dimensionless; it is 0 when the kart is off-road.
    The kart marker disk is treated as road so that the marker does not blind the rays.
    """
    if mask is None:
        mask = road_mask_from_rgb(frame, cfg.hsv_road_lo, cfg.hsv_road_hi)
    road = with_marker_as_road(mask, cfg)
    origin = np.asarray(cfg.kart_px, dtype=float)
    h = cfg.kart_heading_rad
    rays_m = rays_from_mask(road, origin, h, cfg.px_per_m)
    rays = np.clip(rays_m / RAY_MAX, 0.0, 1.0).astype(np.float32)
    ahead = centerline_from_mask(road, origin, h, cfg.px_per_m)
    l_m, r_m = lateral_from_mask(road, origin, h, cfg.px_per_m)
    on_road, _ = frame_signals(mask, cfg)
    # off-road the marker disk is a tiny road patch, so gate lateral on the on-road signal
    lateral = 0.0 if (not on_road or l_m + r_m <= 1e-6) else (r_m - l_m) / (r_m + l_m)
    heading_error = -math.atan2(ahead[0, 1], ahead[0, 0])
    heading_error = (heading_error + math.pi) % (2.0 * math.pi) - math.pi
    return Observation(
        rays=rays,
        speed=max(0.0, float(speed)),
        heading_error=float(heading_error),
        lateral_offset=float(lateral),
        centerline_ahead=ahead,
        drift_charge=float(min(1.0, max(0.0, drift_charge))),
        boost_active=bool(boost_active),
    )
