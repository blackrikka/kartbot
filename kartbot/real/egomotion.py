"""UNTESTED against the real game: pose tracking from a minimap, no game access.

Pure numpy. Takes road masks or RGB frames and returns kart poses in minimap pixels. Nothing here
captures the screen, reads game memory, or sends input. Calibration numbers come from this module
only; the logs never contain images.

Two trackers:
  * EgoTracker: rotating minimap (the outline turns around a fixed kart icon). Keyframe
    registration: each frame is registered against the last keyframe, not against the previous
    frame, so integer-shift bias does not accumulate (see docs/RECORD_PLAN.md section 4.1).
  * IconTracker: static minimap (a dot moves on a fixed outline). Kart icon centroid.

Screen model (rotating), world px with y up, screen px (u = column, v = row) with v down:
    s = kart_px + F . Rz(pi/2 - psi) . (w - p),   F = diag(1, -1)
Between keyframe K and the current frame:
    s_cur - kart = Rz(phi) (s_K - kart) + tau,      phi = psi - psi_K
    p = p_K - Rz(psi - pi/2) . F . tau
The sign of phi is pinned by tests/test_egomotion.py against a renderer that uses the model above.

Registration of one frame against the keyframe (see implementation notes in RECORD_PLAN.md):
  1. angle: rotate the frame about the kart icon for each candidate angle, plain (un-whitened)
     Hann cross-correlation with the keyframe; best peak, 3-point parabola over angles.
  2. integer shift: the cross-correlation peak at the best angle.
  3. sub-pixel shift: direct search on the overlap disk around the kart (no window, bilinear
     sampling, coarse-to-fine 0.5 -> 0.0625 px), maximising the Pearson correlation.
  4. confidence = that Pearson correlation, clipped to [0, 1].

This module imports only numpy and kartbot.real.perception. It does not import the simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kartbot.real.perception import corr_from_power, cross_power, road_mask_from_rgb

HALF_PI = math.pi / 2
_F = np.diag([1.0, -1.0])
SUBPIX_LEVELS = (0.5, 0.25, 0.125, 0.0625)


@dataclass(frozen=True)
class EgoConfig:
    ego_downsample: int = 2
    rot_search_deg: float = 6.0
    rot_step_deg: float = 1.0
    keyframe_max_rot_deg: float = 10.0
    keyframe_max_shift_frac: float = 0.2
    min_conf: float = 0.3


@dataclass(frozen=True)
class EgoStep:
    x: float        # world px, start (0, 0)
    y: float        # world px, y up
    psi: float      # unwrapped heading, start pi/2
    conf: float     # registration confidence in [0, 1]
    valid: bool     # conf >= min_conf and the pose was measured (not extrapolated)
    kf: int         # keyframe id (-1 before the first frame)
    phi: float      # angle relative to the keyframe (0 on a keyframe)


def block_mean(mask: np.ndarray, ds: int) -> np.ndarray:
    """Block-mean downsample by an integer factor, cropping the bottom/right remainder."""
    m = np.asarray(mask, dtype=float)
    if ds <= 1:
        return m.copy()
    H, W = m.shape[0] // ds * ds, m.shape[1] // ds * ds
    m = m[:H, :W]
    return m.reshape(H // ds, ds, W // ds, ds).mean(axis=(1, 3))


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample at continuous index coordinates (integer = pixel centre). Outside = 0."""
    H, W = img.shape
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    fu = u - u0
    fv = v - v0

    def at(vv, uu):
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        return np.where(ok, img[np.clip(vv, 0, H - 1), np.clip(uu, 0, W - 1)], 0.0)

    return ((1 - fv) * ((1 - fu) * at(v0, u0) + fu * at(v0, u0 + 1))
            + fv * ((1 - fu) * at(v0 + 1, u0) + fu * at(v0 + 1, u0 + 1)))


def rotate_about(img: np.ndarray, centre, phi: float, grid_u: np.ndarray,
                 grid_v: np.ndarray) -> np.ndarray:
    """out(y) = img(centre + Rz(phi) (y - centre)), bilinear, off-image = 0.

    grid_u / grid_v are the precomputed (y - centre) components on the pixel-centre grid
    (edge convention: pixel (r, c) has centre (c + 0.5, r + 0.5)).
    Bilinear rather than nearest-neighbour: nearest-neighbour rim jaggies biased the rotation
    estimate by about 0.8 deg at downsample 2 on the synthetic test.
    """
    c, s = math.cos(phi), math.sin(phi)
    su = centre[0] + c * grid_u - s * grid_v - 0.5
    sv = centre[1] + s * grid_u + c * grid_v - 0.5
    return _bilinear(img, su, sv)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 1e-12 else 0.0


def subpixel_shift(kf: np.ndarray, rot: np.ndarray, centre, radius: float,
                   d0: tuple[float, float]) -> tuple[tuple[float, float], float]:
    """Sub-pixel shift d = (du, dv) with kf(z) ~ rot(z + d) on the disk around centre.

    Coarse-to-fine direct search (3x3 per level) starting at the integer estimate d0. Returns
    (d, pearson at d). Un-windowed on purpose: a fixed analysis window pulls small shifts toward
    zero because the content moves under it.
    """
    H, W = kf.shape
    rows, cols = np.mgrid[0:H, 0:W]
    inside = (cols + 0.5 - centre[0]) ** 2 + (rows + 0.5 - centre[1]) ** 2 <= radius * radius
    zu = cols[inside].astype(float)
    zv = rows[inside].astype(float)
    ref = kf[inside]

    def score(du: float, dv: float) -> float:
        return _pearson(ref, _bilinear(rot, zu + du, zv + dv))

    du, dv = float(d0[0]), float(d0[1])
    best = score(du, dv)
    for step in SUBPIX_LEVELS:
        cu, cv = du, dv
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i == 0 and j == 0:
                    continue
                t_u, t_v = cu + i * step, cv + j * step
                sc = score(t_u, t_v)
                if sc > best:
                    best, du, dv = sc, t_u, t_v
    return (du, dv), best


def _rz(theta: float, vec: np.ndarray) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=float)


def _parabola_offset(m: float, c0: float, p: float) -> float:
    """Vertex offset in [-0.5, 0.5] of a 3-point parabola through (-1, m), (0, c0), (1, p)."""
    denom = m - 2.0 * c0 + p
    if denom >= 0.0:      # not a maximum
        return 0.0
    return float(np.clip(0.5 * (m - p) / denom, -0.5, 0.5))


class MaskedNcc:
    """Overlap-normalised correlation of a fixed keyframe A against rotated frames B.

    Score(s) = Pearson of A(x) and B(x+s) over the overlap of the domain with its shift, for
    integer |s| <= rmax. A and B are zero outside the bool mask dom. Zero padding to H+rmax
    keeps the circular correlation alias-free. The keyframe transforms are computed once.
    """

    def __init__(self, A: np.ndarray, dom: np.ndarray, rmax: int):
        H, W = A.shape
        self.rmax = int(rmax)
        self.shape = (H + self.rmax, W + self.rmax)
        f = lambda x: np.fft.rfft2(x, s=self.shape)
        self.inv = lambda X: np.fft.irfft2(X, s=self.shape)
        self.Df = f(dom.astype(float))
        self.Af = f(A)
        self.n = self.inv(np.conj(self.Df) * self.Df)
        self.sA = self.inv(np.conj(self.Af) * self.Df)
        self.sAA = self.inv(np.conj(f(A * A)) * self.Df)
        self.min_overlap = 0.5 * float(dom.sum())
        self.ir = np.arange(-self.rmax, self.rmax + 1) % self.shape[0]
        self.ic = np.arange(-self.rmax, self.rmax + 1) % self.shape[1]

    def best(self, B: np.ndarray):
        """(score, dr, dc) of the best integer shift of B against the keyframe."""
        f = lambda x: np.fft.rfft2(x, s=self.shape)
        Bf = f(B)
        sB = self.inv(np.conj(self.Df) * Bf)
        sAB = self.inv(np.conj(self.Af) * Bf)
        sBB = self.inv(np.conj(self.Df) * f(B * B))
        num = self.n * sAB - self.sA * sB
        den = np.sqrt(np.maximum(self.n * self.sAA - self.sA * self.sA, 0.0)
                      * np.maximum(self.n * sBB - sB * sB, 0.0))
        ok = (self.n >= self.min_overlap) & (den > 1e-9)
        score = np.where(ok, num / np.maximum(den, 1e-12), -2.0)
        sub = score[np.ix_(self.ir, self.ic)]
        i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return float(sub[i, j]), int(i - self.rmax), int(j - self.rmax)


class EgoTracker:
    """Keyframe registration of a rotating minimap. Feed one road mask per frame to update()."""

    def __init__(self, kart_px, cfg: EgoConfig | None = None, marker_radius_px: float = 4.0):
        self.cfg = cfg or EgoConfig()
        if self.cfg.ego_downsample < 1:
            raise ValueError("ego_downsample must be >= 1")
        self.kart_px = (float(kart_px[0]), float(kart_px[1]))
        self.marker_radius_px = float(marker_radius_px)
        self._grid_shape = None
        # keyframe
        self._kf = None
        self._kf_pose = (0.0, 0.0, HALF_PI)
        self._kf_id = -1
        # current estimate
        self._pose = (0.0, 0.0, HALF_PI)
        self._vel = (0.0, 0.0)       # per-frame world increment of the last valid frame
        self._dpsi = 0.0
        self._phi_rel = 0.0          # angle of the last valid frame relative to the keyframe
        self._need_kf = False
        self._started = False
        self._k = None
        self._ncc = None
        self._ncc_kf_id = -2

    # ------------------------------------------------------------------ helpers
    def _prepare(self, shape):
        if self._grid_shape == shape:
            return
        H, W = shape
        rows, cols = np.mgrid[0:H, 0:W]
        self._gu = cols + 0.5 - self._k[0]
        self._gv = rows + 0.5 - self._k[1]
        self._disk = (cols + 0.5 - self._k[0]) ** 2 + (rows + 0.5 - self._k[1]) ** 2 \
            <= (self.marker_radius_px / self.cfg.ego_downsample) ** 2
        # overlap radius: the registration disk stays inside the frame for any small rotation
        edge = min(self._k[0], W - self._k[0], self._k[1], H - self._k[1])
        self._radius = max(4.0, edge - 2.0)
        # registration domain: the central disk minus the kart marker (fixed in the image)
        disk_r = (cols + 0.5 - self._k[0]) ** 2 + (rows + 0.5 - self._k[1]) ** 2 <= self._radius ** 2
        self._dom = disk_r & ~self._disk
        self._grid_shape = shape

    def _register(self, cur: np.ndarray, phi_pred: float):
        """Return (phi, tau_ds, conf) of cur relative to the keyframe. tau is in downsampled px.

        Angle and integer shift come from the overlap-normalised correlation (MaskedNcc), not
        from a plain cross-correlation: un-normalised correlation favours zero shift because
        the overlap shrinks with the shift. The sub-pixel stage then refines the integer seed.
        """
        cfg = self.cfg
        step = math.radians(cfg.rot_step_deg)
        n = int(round(cfg.rot_search_deg / cfg.rot_step_deg))
        angles = phi_pred + step * np.arange(-n, n + 1)
        rmax = int(cfg.keyframe_max_shift_frac * min(cur.shape)) + 2
        dom = self._dom
        if self._ncc is None or self._ncc_kf_id != self._kf_id:
            self._ncc = MaskedNcc(self._kf * dom, dom, rmax)
            self._ncc_kf_id = self._kf_id
        scores = []
        seeds = []
        for a in angles:
            rot = rotate_about(cur, self._k, float(a), self._gu, self._gv) * dom
            score, dr, dc = self._ncc.best(rot)
            scores.append(score)
            seeds.append((dc, dr))
        scores = np.asarray(scores)
        i = int(np.argmax(scores))
        phi = float(angles[i])
        if 0 < i < len(angles) - 1:
            phi += step * _parabola_offset(scores[i - 1], scores[i], scores[i + 1])
        shifts = seeds[i]
        dc, dr = shifts
        rot = rotate_about(cur, self._k, phi, self._gu, self._gv)
        d, conf = subpixel_shift(self._kf, rot, self._k, self._radius, shifts)
        tau_ds = _rz(phi, np.asarray(d))
        return phi, tau_ds, float(np.clip(conf, 0.0, 1.0))

    def _set_keyframe(self, cur: np.ndarray, pose) -> None:
        self._kf = cur
        self._kf_pose = pose
        self._kf_id += 1
        self._phi_rel = 0.0

    # ------------------------------------------------------------------- update
    def update(self, mask_m) -> EgoStep:
        ds = self.cfg.ego_downsample
        cur = block_mean(np.asarray(mask_m, dtype=bool), ds)
        self._k = (self.kart_px[0] / ds, self.kart_px[1] / ds)
        self._prepare(cur.shape)
        # The kart icon is not road. Fill its disk with the mean so it adds nothing to the
        # registration (a hole at a fixed place would pull the shift toward zero).
        free = ~self._disk
        if free.any():
            cur = cur.copy()
            cur[self._disk] = float(cur[free].mean())

        if not self._started:
            self._started = True
            self._set_keyframe(cur, self._pose)
            return self._step(valid=True, conf=1.0)

        H, W = cur.shape
        phi_pred = self._phi_rel + self._dpsi
        phi, tau_ds, conf = self._register(cur, phi_pred)
        if conf < self.cfg.min_conf:
            # predict: constant velocity and yaw rate from the last valid frame
            self._need_kf = True
            x, y, psi = self._pose
            self._pose = (x + self._vel[0], y + self._vel[1], psi + self._dpsi)
            return self._step(valid=False, conf=conf)

        psi = self._kf_pose[2] + phi
        tau = tau_ds * float(ds)
        px_k, py_k, _ = self._kf_pose
        disp = -_rz(psi - HALF_PI, _F @ tau)
        p = np.array([px_k, py_k]) + disp
        old = self._pose
        self._vel = (float(p[0] - old[0]), float(p[1] - old[1]))
        self._dpsi = float(psi - old[2])
        self._pose = (float(p[0]), float(p[1]), float(psi))
        self._phi_rel = phi
        shift_lim = self.cfg.keyframe_max_shift_frac * min(H, W)
        if (self._need_kf or abs(phi) > math.radians(self.cfg.keyframe_max_rot_deg)
                or float(np.hypot(*tau_ds)) > shift_lim):
            self._need_kf = False
            self._set_keyframe(cur, self._pose)
        return self._step(valid=True, conf=conf)

    def _step(self, valid: bool, conf: float) -> EgoStep:
        x, y, psi = self._pose
        return EgoStep(x=x, y=y, psi=psi, conf=float(conf), valid=bool(valid), kf=self._kf_id,
                       phi=float(self._phi_rel))


class IconTracker:
    """Static minimap: centroid of the kart icon colour, nearest blob to the previous position."""

    def __init__(self, hsv_lo, hsv_hi, min_px: int = 4, max_px: int = 400,
                 search_radius_px: float = 40.0, start_uv=None):
        self.hsv_lo = tuple(float(x) for x in hsv_lo)
        self.hsv_hi = tuple(float(x) for x in hsv_hi)
        self.min_px = int(min_px)
        self.max_px = int(max_px)
        self.search_radius_px = float(search_radius_px)
        self._prev = None if start_uv is None else (float(start_uv[0]), float(start_uv[1]))
        self._counts: list[int] = []
        self._ref = None

    def update(self, frame_rgb: np.ndarray):
        """Return (u, v, conf, count, valid) for one RGB frame. (u, v) are NaN when no blob."""
        mask = road_mask_from_rgb(frame_rgb, self.hsv_lo, self.hsv_hi)
        seed = self._seed(mask)
        if seed is None:
            return float("nan"), float("nan"), 0.0, 0, False
        pix = self._flood(mask, seed)
        count = len(pix)
        if count < self.min_px or count > self.max_px:
            return float("nan"), float("nan"), 0.0, count, False
        if len(self._counts) < 20:
            self._counts.append(count)
            self._ref = float(np.median(self._counts))
        conf = float(np.clip(count / self._ref, 0.0, 1.0)) if self._ref else 0.0
        rows = np.array([p[0] for p in pix], dtype=float)
        cols = np.array([p[1] for p in pix], dtype=float)
        u = float(cols.mean() + 0.5)
        v = float(rows.mean() + 0.5)
        self._prev = (u, v)
        return u, v, conf, count, True

    def _seed(self, mask: np.ndarray):
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            return None
        if self._prev is None:
            ref = (mask.shape[1] / 2.0, mask.shape[0] / 2.0)
        else:
            ref = self._prev
        d2 = (cols + 0.5 - ref[0]) ** 2 + (rows + 0.5 - ref[1]) ** 2
        within = d2 <= self.search_radius_px ** 2 if self._prev is not None else np.ones_like(d2, bool)
        if not within.any():
            return None
        idx = np.flatnonzero(within)[int(np.argmin(d2[within]))]
        return int(rows[idx]), int(cols[idx])

    def _flood(self, mask: np.ndarray, seed):
        """4-connected flood fill from seed. Stops once the blob exceeds max_px (not a blob)."""
        H, W = mask.shape
        seen = {seed}
        stack = [seed]
        out = []
        while stack and len(seen) <= self.max_px + 1:
            r, c = stack.pop()
            out.append((r, c))
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return out
