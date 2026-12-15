"""Shared helpers for synthetic map-import tests. No game art is used anywhere in the tests."""

from __future__ import annotations

import numpy as np
from matplotlib import image as mpimg


def ellipse_pts(cx, cy, a, b, n=600):
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + a * np.cos(th), cy + b * np.sin(th)])


def draw_polyline(shape, pts, radius: float, closed: bool = True) -> np.ndarray:
    """Boolean mask of a thick polyline (pixels within `radius` of the curve); x = col, y = row."""
    h, w = shape
    pts = np.asarray(pts, dtype=float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    out = np.zeros(shape, dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    dense = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.hypot(*(b - a)))) + 1
        t = np.linspace(0.0, 1.0, n)[:, None]
        dense.append(a + t * (b - a))
    dense = np.vstack(dense)[::2]
    r = int(np.ceil(radius)) + 1
    for x, y in dense:
        x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
        y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
        sub = out[y0:y1, x0:x1]
        d2 = (xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2
        sub |= d2 <= radius * radius
    return out


def lemniscate_pts(cx, cy, A, B, n=800):
    """Closed figure-eight (Gerono lemniscate): two lobes that cross at the centre."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + A * np.sin(t), cy + B * np.sin(t) * np.cos(t)])


def write_rgb(path, rgb: np.ndarray):
    mpimg.imsave(str(path), np.clip(rgb, 0.0, 1.0))
    return path


def ring_image(path, shape=(200, 260), ellipse=(130, 100, 80, 50), radius=4.0,
               bg=0.1, fg=1.0):
    """White road ring on a dark background, saved as PNG. Returns (path, road_mask)."""
    cx, cy, a, b = ellipse
    road = draw_polyline(shape, ellipse_pts(cx, cy, a, b), radius)
    rgb = np.full(shape + (3,), bg)
    rgb[road] = fg
    return write_rgb(path, rgb), road




def figure8_control_points(A: float = 200.0, B: float = 286.0, n: int = 100) -> np.ndarray:
    """Control points of a figure-eight loop (Gerono lemniscate) with the crossing at the centre.

    Sample 0 is the rightmost point of the loop, away from the crossing. The acute crossing
    angle is about 70 deg for B = 1.43 A. Length about 1.5 km for A = 200.
    """
    t = np.pi / 2 + np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([A * np.sin(t), B * np.sin(t) * np.cos(t)])
