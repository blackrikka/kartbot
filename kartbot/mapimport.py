"""Import a user-captured track outline image as a simulator Track.

Only images the user captured themselves are meant as input. No game files are read.

numpy only. Image decoding uses matplotlib.image.imread (matplotlib is already a dependency and
needs Pillow for JPEG). The debug overlay uses the matplotlib OO API, no pyplot.

Pipeline (see import_map): mask -> clean -> hole check -> skeleton -> prune -> order loop ->
pixel-to-world -> scale -> smooth/resample -> start/direction -> boost pads -> validate.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np

from kartbot.track import Track
from kartbot.tracks import ALL_TRACKS, MAP_FORMAT, MAP_FORMAT_CROSSING

FORMAT = MAP_FORMAT
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))


class MapImportError(ValueError):
    """An outline cannot be imported. The message is one line plus a hint."""

    debug_info: dict | None = None  # partial results, used for --debug-png on refusal


# ---------------------------------------------------------------- image loading
def _read_rgb(path) -> np.ndarray:
    import matplotlib.image as mpimg

    try:
        arr = np.asarray(mpimg.imread(str(path)))
    except Exception as exc:  # unreadable file, unknown format
        raise MapImportError(f"cannot read image {path}: {exc}") from exc
    if arr.dtype.kind in "ui":
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return np.clip(arr[:, :, :3], 0.0, 1.0)


def _downscale_factor(shape, max_side: int) -> int:
    return max(1, math.ceil(max(shape[0], shape[1]) / float(max_side)))


def _box_downscale(arr: np.ndarray, f: int) -> np.ndarray:
    if f <= 1:
        return arr
    h2, w2 = arr.shape[0] // f * f, arr.shape[1] // f * f
    a = arr[:h2, :w2]
    return a.reshape(h2 // f, f, w2 // f, f, arr.shape[2]).mean(axis=(1, 3)).astype(np.float32)


def load_image(path, max_side: int = 600) -> np.ndarray:
    """RGB float image in [0, 1], box-downscaled by an integer factor so max side <= max_side."""
    raw = _read_rgb(path)
    return _box_downscale(raw, _downscale_factor(raw.shape, max_side))


# ---------------------------------------------------------------- morphology
def _shift_stack(m: np.ndarray, r: int):
    """Yield the (2r+1)^2 shifted views of m (zero padded)."""
    h, w = m.shape
    p = np.pad(m, r, mode="constant", constant_values=False)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            yield p[dy:dy + h, dx:dx + w]


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    out = np.zeros_like(m, dtype=bool)
    for v in _shift_stack(m, r):
        out |= v
    return out


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    out = np.ones_like(m, dtype=bool)
    for v in _shift_stack(m, r):
        out &= v  # zero padding erodes the image border too
    return out


def label(mask: np.ndarray, connectivity: int = 8):
    """Connected components by BFS. Returns (labels int32 (H, W), count). Labels start at 1."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    wp = w + 2
    padded = np.zeros((h + 2, wp), dtype=bool)
    padded[1:-1, 1:-1] = m
    on = padded.ravel().tolist()
    lab = [0] * len(on)
    offs = [-1, 1, -wp, wp]
    if connectivity == 8:
        offs += [-wp - 1, -wp + 1, wp - 1, wp + 1]
    n = 0
    for s0 in np.flatnonzero(padded.ravel()).tolist():
        if lab[s0]:
            continue
        n += 1
        lab[s0] = n
        stack = [s0]
        while stack:
            i = stack.pop()
            for o in offs:
                j = i + o
                if on[j] and not lab[j]:
                    lab[j] = n
                    stack.append(j)
    out = np.array(lab, dtype=np.int32).reshape(h + 2, wp)[1:-1, 1:-1]
    return out, n


def _holes(mask: np.ndarray):
    """Background components (4-connected) not touching the image border.

    Returns (labels, [(label, area), ...]) for the enclosed background regions.
    """
    bg, n = label(~mask, connectivity=4)
    border = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])).tolist())
    areas = np.bincount(bg.ravel(), minlength=n + 1)
    enclosed = [(k, int(areas[k])) for k in range(1, n + 1) if k not in border]
    return bg, enclosed


def count_holes(mask: np.ndarray) -> list[int]:
    """Areas (px) of background regions that are fully enclosed by the mask, largest first."""
    _, enclosed = _holes(np.asarray(mask, dtype=bool))
    return sorted((a for _, a in enclosed), reverse=True)


def clean_mask(mask, close_px: int = 2, open_px: int = 1,
               min_hole_frac: float = 0.002) -> np.ndarray:
    """Close small gaps, open specks, keep the largest 8-connected component, fill tiny holes."""
    m = np.asarray(mask, dtype=bool)
    if close_px > 0:
        m = _erode(_dilate(m, close_px), close_px)
    if open_px > 0:
        m = _dilate(_erode(m, open_px), open_px)
    if not m.any():
        return m
    lab, n = label(m, connectivity=8)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    keep = lab == int(np.argmax(sizes))
    bg, enclosed = _holes(keep)
    limit = min_hole_frac * keep.size
    for k, area in enclosed:
        if area < limit:
            keep[bg == k] = True
    return keep


# ---------------------------------------------------------------- skeleton and loop
def _ring(p: np.ndarray):
    """8 neighbours of the interior of padded array p, in clockwise order from north."""
    h, w = p.shape[0] - 2, p.shape[1] - 2
    return [
        p[0:h, 1:w + 1],        # N
        p[0:h, 2:w + 2],        # NE
        p[1:h + 1, 2:w + 2],    # E
        p[2:h + 2, 2:w + 2],    # SE
        p[2:h + 2, 1:w + 1],    # S
        p[2:h + 2, 0:w],        # SW
        p[1:h + 1, 0:w],        # W
        p[0:h, 0:w],            # NW
    ]


def _neighbour_count(s: np.ndarray) -> np.ndarray:
    p = np.pad(s.astype(bool), 1)
    return sum(v.astype(np.int8) for v in _ring(p))


def _crossing_number(s: np.ndarray) -> np.ndarray:
    p = np.pad(s.astype(bool), 1)
    nb = _ring(p)
    cn = np.zeros(s.shape, dtype=np.int8)
    for i in range(8):
        cn += (~nb[i] & nb[(i + 1) % 8]).astype(np.int8)
    return cn


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, vectorised over the whole image."""
    img = np.pad(np.asarray(mask, dtype=bool), 1)
    while True:
        changed = False
        for step in (0, 1):
            nb = _ring(img)
            p2, p4, p6, p8 = nb[0], nb[2], nb[4], nb[6]
            b = sum(v.astype(np.int8) for v in nb)
            seq = nb + [nb[0]]
            a = sum((~seq[i] & seq[i + 1]).astype(np.int8) for i in range(8))
            if step == 0:
                c1 = ~(p2 & p4 & p6)
                c2 = ~(p4 & p6 & p8)
            else:
                c1 = ~(p2 & p4 & p8)
                c2 = ~(p2 & p6 & p8)
            cond = img[1:-1, 1:-1] & (b >= 2) & (b <= 6) & (a == 1) & c1 & c2
            if cond.any():
                img[1:-1, 1:-1] &= ~cond
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].copy()


def prune_spurs(skel: np.ndarray, max_iter: int | None = None) -> np.ndarray:
    """Remove end pixels repeatedly. A stub disappears back to its junction; a closed loop has
    no end pixels and is left alone."""
    s = np.asarray(skel, dtype=bool).copy()
    it = 0
    while max_iter is None or it < max_iter:
        ends = s & (_neighbour_count(s) == 1)
        if not ends.any():
            break
        s[ends] = False
        it += 1
    return s


def _first_px(mask: np.ndarray):
    """(x, y) = (col, row) of the first True pixel in row-major order, or None."""
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return None
    r, c = pts[0]
    return int(c), int(r)


def _walk_crossings(s: np.ndarray, stroke_px: float):
    """Ordered loop through a skeleton with X-junctions (overpass crossings).

    Each junction is a region (its junction pixels dilated by the stroke radius). The walk
    follows the skeleton as in order_loop but never visits region pixels; on entering a region
    it leaves through the unused arm that continues straightest, adding straight pixels across
    the region. Every region must have exactly four arms and be traversed exactly twice.
    Returns ((N, 2) x=col, y=row pixels, number of crossings).
    """
    h, w = s.shape
    jmask = s & (_crossing_number(s) >= 3)
    if not jmask.any():
        return order_loop(s), 0
    r_px = max(3, int(round(stroke_px)))
    reg_lab, n_reg = label(_dilate(jmask, r_px), connectivity=8)
    reg_any = reg_lab > 0
    ring_all = _dilate(reg_any, 2) & ~reg_any & s
    ring_lab, _ = label(ring_all, connectivity=8)

    region_arms: dict[int, list[int]] = {}
    arm_info: dict[int, dict] = {}
    for rid in range(1, n_reg + 1):
        reg = reg_lab == rid
        cen = np.argwhere(reg).mean(axis=0)
        touch = _dilate(reg, 2) & ring_all
        arms = sorted(set(ring_lab[touch].tolist()) - {0})
        jx = (int(round(cen[1])), int(round(cen[0])))
        if len(arms) != 4:
            raise MapImportError(
                f"track outline branches (junction near px {jx} has {len(arms)} arms, not "
                "4); --allow-crossing only accepts straight overpass crossings")
        region_arms[rid] = arms
        for a in arms:
            pix = np.argwhere(ring_lab == a)
            far = pix[int(np.argmax(((pix - cen) ** 2).sum(axis=1)))]
            arm_info[a] = {"region": rid, "exit": (int(far[0]), int(far[1])),
                           "dir": far - cen, "pixels": pix}

    visited = np.zeros_like(s)
    used: set[int] = set()
    trav: dict[int, list[int]] = {rid: [] for rid in range(1, n_reg + 1)}
    starts = np.argwhere(s & ~reg_any)
    if len(starts) == 0:
        raise MapImportError("no closed loop found: the skeleton lies inside junctions")
    start = (int(starts[0][0]), int(starts[0][1]))
    path = [start]
    visited[start] = True
    cur = start
    nb = _N4 + _DIAG

    def inside(p):
        return 0 <= p[0] < h and 0 <= p[1] < w

    while True:
        nxt = None
        for dr, dc in nb:
            p = (cur[0] + dr, cur[1] + dc)
            if inside(p) and s[p] and not reg_any[p] and not visited[p]:
                nxt = p
                break
        if nxt is not None:
            visited[nxt] = True
            path.append(nxt)
            cur = nxt
            continue
        entry = None
        for dr, dc in nb:
            p = (cur[0] + dr, cur[1] + dc)
            if inside(p) and s[p] and reg_any[p]:
                entry = int(reg_lab[p])
                break
        if entry is None:
            break
        entry_arm = int(ring_lab[cur])
        if entry_arm == 0 or arm_info[entry_arm]["region"] != entry:
            raise MapImportError("track outline branches: the walk could not follow the "
                                 "junction (try --debug-png and a smaller --close-px)")
        if entry_arm in used:
            break
        used.add(entry_arm)
        visited[ring_lab == entry_arm] = True
        inc = np.array(cur, dtype=float) - np.array(path[max(0, len(path) - 8)], dtype=float)
        cands = [a for a in region_arms[entry] if a not in used]
        if not cands:
            break
        best = max(cands, key=lambda a: float(arm_info[a]["dir"] @ inc))
        used.add(best)
        visited[ring_lab == best] = True
        trav[entry].append(len(path))
        ex = arm_info[best]["exit"]
        n = max(abs(ex[0] - cur[0]), abs(ex[1] - cur[1]))
        for t in range(1, n):
            q = (int(round(cur[0] + (ex[0] - cur[0]) * t / n)),
                 int(round(cur[1] + (ex[1] - cur[1]) * t / n)))
            if q != path[-1]:
                path.append(q)
        path.append(ex)
        visited[ex] = True
        cur = ex

    for rid, t in trav.items():
        if len(t) != 2:
            jx = np.argwhere(reg_lab == rid).mean(axis=0)
            raise MapImportError(
                f"track outline branches: junction near px ({jx[1]:.0f},{jx[0]:.0f}) was "
                f"passed {len(t)} time(s), expected 2 (one overpass crossing)")
    total = int((s & ~reg_any).sum())
    coverage = int((visited & s & ~reg_any).sum()) / max(1, total)
    closed = len(path) > 2 and max(abs(cur[0] - start[0]), abs(cur[1] - start[1])) <= 1
    if not closed or coverage < 0.9:
        raise MapImportError(
            f"track outline does not close into a loop (walk covers {coverage:.0%} of the "
            "skeleton)")
    pts = np.array([(c, r) for r, c in path], dtype=float)
    return pts, n_reg


def order_loop(skel: np.ndarray, allow_crossing: bool = False, stroke_px: float | None = None):
    """Ordered (N, 2) pixel loop (x = col, y = row) through a one-pixel-wide closed skeleton.

    Raises MapImportError for junctions, open ends, or a walk that does not close.
    With allow_crossing=True, straight-through X-junctions (overpass crossings) are walked
    and the result is (pixels, number_of_crossings); stroke_px (road thickness in px) sizes
    the junction regions.
    """
    s = np.asarray(skel, dtype=bool)
    if s.sum() < 8:
        raise MapImportError("no closed loop found: the skeleton is too short")
    if allow_crossing:
        if stroke_px is None:
            raise ValueError("order_loop(allow_crossing=True) needs stroke_px")
        end = _first_px(s & (_neighbour_count(s) == 1))
        if end is not None:
            raise MapImportError(
                f"track outline is open: it ends at px {end} and does not close into a loop")
        return _walk_crossings(s, float(stroke_px))
    junction = _first_px(s & (_crossing_number(s) >= 3))
    if junction is not None:
        raise MapImportError(
            f"track outline crosses itself or branches (junction near px {junction}). "
            "The simulator needs a non-self-intersecting loop. Options: (a) check with "
            "--debug-png; (b) trace the centreline yourself as an ordered CSV (--outline-csv), "
            "still refused if it self-intersects.")
    end = _first_px(s & (_neighbour_count(s) == 1))
    if end is not None:
        raise MapImportError(
            f"track outline is open: it ends at px {end} and does not close into a loop")

    h, w = s.shape
    visited = np.zeros_like(s)
    start = tuple(int(v) for v in np.argwhere(s)[0])
    path = [start]
    visited[start] = True
    cur = start
    total = int(s.sum())
    while True:
        nxt = None
        for dr, dc in _N4 + _DIAG:  # prefer 4-neighbours, so bumps are not cut diagonally
            r, c = cur[0] + dr, cur[1] + dc
            if 0 <= r < h and 0 <= c < w and s[r, c] and not visited[r, c]:
                nxt = (r, c)
                break
        if nxt is None:
            break
        visited[nxt] = True
        path.append(nxt)
        cur = nxt
    coverage = len(path) / total
    closed = len(path) > 2 and max(abs(cur[0] - start[0]), abs(cur[1] - start[1])) <= 1
    if not closed or coverage < 0.9:
        raise MapImportError(
            f"track outline does not close into a loop (walk covers {coverage:.0%} of the "
            "skeleton)")
    return np.array([(c, r) for r, c in path], dtype=float)


def _min_dist(pts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    out = np.empty(len(pts))
    chunk = 512
    for i in range(0, len(pts), chunk):
        d2 = ((pts[i:i + chunk, None, :] - targets[None, :, :]) ** 2).sum(axis=2)
        out[i:i + chunk] = np.sqrt(d2.min(axis=1))
    return out


def half_width_px(skel_pts: np.ndarray, mask: np.ndarray) -> float:
    """Median half width (px) of the road around the skeleton.

    The road edge lies between the last road pixel centre and the first background pixel
    centre, so per skeleton point we average the distances to both, then take the median.
    """
    m = np.asarray(mask, dtype=bool)
    inner = np.argwhere(m & ~_erode(m, 1))[:, ::-1].astype(float)   # (x, y) road boundary
    outer = np.argwhere(~m & _dilate(m, 1))[:, ::-1].astype(float)  # background next to road
    pts = np.asarray(skel_pts, dtype=float)
    if len(inner) == 0 or len(outer) == 0 or len(pts) == 0:
        return 0.0
    edge_mid = 0.5 * (_min_dist(pts, inner) + _min_dist(pts, outer))
    return float(np.median(edge_mid))


# ---------------------------------------------------------------- road mask
def otsu_threshold(values: np.ndarray) -> float:
    hist, edges = np.histogram(np.asarray(values, dtype=float).ravel(), bins=256, range=(0, 1))
    total = hist.sum()
    if total == 0:
        return 0.5
    p = hist / total
    centres = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centres)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * w0 - mu) ** 2 / (w0 * (1.0 - w0))
    between[~np.isfinite(between)] = 0.0
    k = int(np.argmax(between))
    return float(edges[k + 1])


def road_mask(img: np.ndarray, mode: str = "brightness", threshold: float | None = None,
              invert: bool = False, road_color=None, tol: float = 0.15,
              crop=None) -> np.ndarray:
    """Boolean road mask, same size as img; False outside crop.

    mode:
      brightness  mean RGB > threshold (Otsu when None); invert keeps mean RGB <= threshold
      color       Euclidean RGB distance to road_color (0-255 units) <= tol (0-1 units)
      white       min channel >= threshold (default 0.85) and (max - min) <= tol
    crop: (x0, y0, x1, y1) in img pixels, end exclusive.
    """
    img = np.asarray(img, dtype=float)
    h, w = img.shape[:2]
    if crop is not None:
        x0, y0, x1, y1 = (round(v) for v in crop)
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            raise MapImportError(f"empty --crop {crop} for image of size {w}x{h}")
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    sub = img[y0:y1, x0:x1]
    if mode == "brightness":
        g = sub.mean(axis=2)
        thr = otsu_threshold(g) if threshold is None else float(threshold)
        m = (g <= thr) if invert else (g > thr)
    elif mode == "color":
        if road_color is None:
            raise MapImportError("--mode color needs --road-color R,G,B")
        c = np.asarray(road_color, dtype=float).reshape(3) / 255.0
        m = np.sqrt(((sub - c) ** 2).sum(axis=2)) <= float(tol)
        if invert:
            m = ~m
    elif mode == "white":
        thr = 0.85 if threshold is None else float(threshold)
        mn = sub.min(axis=2)
        chroma = sub.max(axis=2) - mn
        m = (mn >= thr) & (chroma <= float(tol))
        if invert:
            m = ~m
    else:
        raise MapImportError(f"unknown mode {mode!r} (brightness, color or white)")
    out = np.zeros((h, w), dtype=bool)
    out[y0:y1, x0:x1] = m
    return out


# ---------------------------------------------------------------- geometry
def smooth_resample(pts, window: int, spacing: float) -> np.ndarray:
    """Circular moving average over `window` points, then equal-arc resampling of the closed
    loop at about `spacing` (same units as pts). Returns (K, 2)."""
    p = np.asarray(pts, dtype=float)
    w = int(window)
    if w >= 3 and len(p) > w:
        h = w // 2
        acc = np.zeros_like(p)
        for k in range(-h, h + 1):
            acc += np.roll(p, k, axis=0)
        p = acc / (2 * h + 1)
    closed = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    k = max(8, round(total / float(spacing)))
    t = np.linspace(0.0, total, k, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def _signed_area(p: np.ndarray) -> float:
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _first_self_crossing(c: np.ndarray):
    """Index of the first segment that properly crosses a non-adjacent segment, or None."""
    k = len(c)
    a = c
    b = np.roll(c, -1, axis=0)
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
        if np.any(ok & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)):
            return i
    return None


def _radii(c: np.ndarray, step: int = 3) -> np.ndarray:
    """Circumradius at every sample of the closed polyline c (inf where undefined)."""
    prev = np.roll(c, step, axis=0)
    nxt = np.roll(c, -step, axis=0)
    a = np.linalg.norm(c - prev, axis=1)
    b = np.linalg.norm(nxt - c, axis=1)
    cc = np.linalg.norm(nxt - prev, axis=1)
    area2 = np.abs((c[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1])
                   - (nxt[:, 0] - prev[:, 0]) * (c[:, 1] - prev[:, 1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = (a * b * cc) / (2.0 * area2)
    return np.where(np.isfinite(radius), radius, np.inf)


def _min_radius(c: np.ndarray, step: int = 3) -> float | None:
    """Smallest circumradius (same units as c) over the closed polyline, or None."""
    if len(c) <= 2 * step:
        return None
    r = _radii(c, step)
    r = r[np.isfinite(r)]
    return float(r.min()) if r.size else None


def validate_centerline(cp_m, width: float, allow_crossing: bool = False) -> list[str]:
    """Raise MapImportError on a bad centreline; return warnings otherwise.

    Default: any self-intersection is an error. allow_crossing=True: crossings must be
    transversal overpasses (Track checks the zones); clearance ignores pairs inside a zone, and
    crossing-only warnings are added (shallow angle, tight ear).
    """
    cp = np.asarray(cp_m, dtype=float)
    if allow_crossing:
        try:
            tr = Track(name="check", control_points=cp, width=width, crossing="overpass")
        except ValueError as exc:
            raise MapImportError(f"crossing geometry refused: {exc}") from exc
    else:
        tr = Track(name="check", control_points=cp, width=width)
    c = tr.centerline
    warnings: list[str] = []
    i = None if allow_crossing else _first_self_crossing(c)
    if i is not None:
        x, y = c[i]
        raise MapImportError(
            f"track centreline crosses itself near ({x:.0f} m, {y:.0f} m) after scaling. "
            "Check the outline in --debug-png.")

    k = len(c)
    ds = tr.length / k
    sep = max(2, math.ceil(2.0 * width / ds))
    idx = np.arange(k)
    zone = tr.zone_mask
    clearance = math.inf
    for i in range(k):
        d = np.abs(idx - i)
        d = np.minimum(d, k - d)
        js = idx[d >= sep]
        if allow_crossing and zone[i]:
            js = js[~zone[js]]   # both samples inside a crossing zone: the junction itself
        if js.size:
            dist = math.sqrt(float(np.min(np.sum((c[js] - c[i]) ** 2, axis=1))))
            clearance = min(clearance, dist)
    if clearance < width:
        warnings.append(
            f"two parts of the track are only {clearance:.1f} m apart (road width {width:.1f} m): "
            "the road edges overlap. Consider a smaller --width-m.")

    rmin = _min_radius(c)
    if rmin is not None and rmin < width / 2.0:
        warnings.append(
            f"tight corner (radius {rmin:.1f} m) is smaller than half the road width "
            f"({width / 2.0:.1f} m): edges may fold over")
    if allow_crossing:
        for _, _, ang in tr.crossings:
            if ang < 45.0:
                warnings.append(
                    f"crossing angle {ang:.0f} deg is shallow (< 45): the two passes run close "
                    "together near the junction")
        radii = _radii(c)
        for u, b, _ in tr.crossings:
            gap = min((b - u) % k, (u - b) % k)
            ear = [(u + d) % k for d in range(gap)] if (b - u) % k <= (u - b) % k \
                else [(b + d) % k for d in range(gap)]
            r_ear = float(np.min(radii[np.asarray(ear)]))
            if r_ear < 12.0:
                warnings.append(
                    f"tight ear (radius {r_ear:.1f} m, {gap * tr.ds:.0f} m long): the kart may "
                    "need to brake hard there")
    return warnings


# ---------------------------------------------------------------- outline CSV
def _read_outline_csv(path) -> np.ndarray:
    pts = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        try:
            pts.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue  # header or junk line
    if len(pts) < 8:
        raise MapImportError(f"--outline-csv {path} needs at least 8 'x,y' rows (got {len(pts)})")
    return np.asarray(pts, dtype=float)


# ---------------------------------------------------------------- pipeline
def import_map(img_path, name: str, length_m: float, *, mode: str = "brightness",
               threshold: float | None = None, invert: bool = False, road_color=None,
               tol: float = 0.15, crop=None, width_m: float | None = None,
               clockwise: bool = False, start=None, boosts=(), outline_csv=None,
               max_side: int = 600, close_px: int = 2, open_px: int = 1,
               min_hole_frac: float = 0.002, allow_crossing: bool = False) -> tuple[dict, dict]:
    """Import one outline image. Returns (track_json, debug_info).

    All crop/start/boost coordinates are in the ORIGINAL image pixels (x, y).
    allow_crossing=True accepts overpass crossings (one enclosed region per pass pair plus
    one); the JSON is then format kartbot-track/2.
    Raises MapImportError; the exception's debug_info holds the partial results so the CLI
    can still write the debug PNG.
    """
    info: dict = {}
    try:
        return _import(info, img_path, name, length_m, mode=mode, threshold=threshold,
                       invert=invert, road_color=road_color, tol=tol, crop=crop,
                       width_m=width_m, clockwise=clockwise, start=start, boosts=boosts,
                       outline_csv=outline_csv, max_side=max_side, close_px=close_px,
                       open_px=open_px, min_hole_frac=min_hole_frac,
                       allow_crossing=allow_crossing)
    except MapImportError as exc:
        exc.debug_info = info
        raise


def _import(info, img_path, name, length_m, *, mode, threshold, invert, road_color, tol, crop,
            width_m, clockwise, start, boosts, outline_csv, max_side, close_px, open_px,
            min_hole_frac, allow_crossing):
    if not _NAME_RE.match(name or ""):
        raise MapImportError("name must match [A-Za-z0-9_-]+")
    if name in ALL_TRACKS:
        raise MapImportError(f"name {name!r} is a built-in track; choose another name")
    if not length_m or length_m <= 0:
        raise MapImportError("--length-m must be a positive number")
    if width_m is not None and width_m <= 0:
        raise MapImportError("--width-m must be positive")
    if outline_csv is None and not Path(img_path).is_file():
        raise MapImportError(f"image not found: {img_path}")

    raw = _read_rgb(img_path)
    orig_h, orig_w = raw.shape[:2]
    f = _downscale_factor(raw.shape, max_side)
    img = _box_downscale(raw, f)
    info.update(img=img, factor=f, image_size=[orig_w, orig_h])
    del raw

    def down(p):
        return None if p is None else (p[0] / f, p[1] / f)

    sha = hashlib.sha256(Path(img_path).read_bytes()).hexdigest()
    mask = None
    holes: list[int] = []

    n_cross = 0
    if outline_csv is not None:
        if allow_crossing:
            raise MapImportError("--allow-crossing needs an image mask, not --outline-csv")
        pts_px = _read_outline_csv(outline_csv) / f
        if width_m is None:
            raise MapImportError("--outline-csv needs --width-m (no road mask to measure width)")
    else:
        crop_ds = None if crop is None else tuple(v / f for v in crop)
        mask = road_mask(img, mode=mode, threshold=threshold, invert=invert,
                         road_color=road_color, tol=tol, crop=crop_ds)
        if not mask.any():
            raise MapImportError(
                f"no road pixels found (mode={mode}); adjust --threshold, --road-color, --tol "
                "or --crop")
        mask = clean_mask(mask, close_px=close_px, open_px=open_px, min_hole_frac=min_hole_frac)
        info["mask"] = mask
        if not mask.any():
            raise MapImportError("no road pixels left after cleaning; adjust the mask options")
        _, enclosed = _holes(mask)
        holes = sorted((a for _, a in enclosed), reverse=True)
        info["holes"] = holes
        if len(holes) == 0:
            raise MapImportError(
                "no closed loop found: the road mask has no enclosed region. Check --debug-png; "
                "for a thin outline try --mode white or --mode color with a larger --tol")
        skel = prune_spurs(skeletonize(mask))
        info["skel"] = skel
        if not allow_crossing and len(holes) >= 2:
            jn = _first_px(skel & (_crossing_number(skel) >= 3))
            if jn is None:
                jn = (orig_w // 2, orig_h // 2)
            else:
                jn = (jn[0] * f, jn[1] * f)
            raise MapImportError(
                f"track outline crosses itself or branches ({len(holes)} enclosed regions; "
                f"junction near px ({jn[0]:.0f},{jn[1]:.0f})). The simulator needs a "
                "non-self-intersecting loop. Options: (a) check with --debug-png; (b) if it is "
                "an overpass, use --allow-crossing; (c) trace the centreline yourself as an "
                "ordered CSV (--outline-csv), still refused if it self-intersects.")
        if not allow_crossing:
            pts_px = order_loop(skel)
        else:
            stroke_px = 2.0 * half_width_px(np.argwhere(skel)[:, ::-1].astype(float), mask)
            pts_px, n_cross = order_loop(skel, allow_crossing=True,
                                         stroke_px=max(1.0, stroke_px))
            if len(holes) != 1 + n_cross:
                raise MapImportError(
                    f"track outline branches ({len(holes)} enclosed regions, {n_cross} "
                    "overpass crossing(s) found). --allow-crossing only accepts loops whose "
                    "enclosed regions are 1 + the number of straight overpass crossings.")
        info["n_crossings"] = n_cross

    perim_px = float(np.hypot(*np.diff(np.vstack([pts_px, pts_px[:1]]), axis=0).T).sum())
    m_per_px = length_m / perim_px

    half_px = None
    if mask is not None:
        half_px = half_width_px(pts_px, mask)
        if half_px < 0.5 and width_m is None:
            raise MapImportError("road is too thin to measure a width; pass --width-m")
        thick_px = 2.0 * half_px
    else:
        thick_px = 5.0
    window = int(min(9, max(3, round(thick_px))))
    if window % 2 == 0:
        window += 1

    spacing_px = max(2.0, 10.0 / m_per_px)
    cp_px = smooth_resample(pts_px, window, spacing_px)
    start_px = down(start) if start is not None else (pts_px[0, 0], pts_px[0, 1])

    def to_world(px):
        px = np.asarray(px, dtype=float)
        x = px[:, 0] * m_per_px
        if clockwise:
            x = -x
        return np.column_stack([x, -px[:, 1] * m_per_px])

    cp = to_world(cp_px)
    d = np.hypot(cp_px[:, 0] - start_px[0], cp_px[:, 1] - start_px[1])
    k0 = int(np.argmin(d))
    cp = np.roll(cp, -k0, axis=0)
    if _signed_area(cp) < 0:  # always drive counter-clockwise; the start point stays first
        cp = np.vstack([cp[:1], cp[1:][::-1]])

    tr = Track(name=name, control_points=cp, width=1.0)
    scale = length_m / tr.length
    if abs(scale - 1.0) > 0.02:
        cp = cp * scale
        m_per_px *= scale
        tr = Track(name=name, control_points=cp, width=1.0)
    length_actual = float(tr.length)

    if width_m is not None:
        width = float(width_m)
        width_src = "argument"
    else:
        width = 2.0 * half_px * m_per_px
        width_src = "measured"

    crossing_mode = "overpass" if (allow_crossing and n_cross > 0) else "forbid"
    try:
        tr = Track(name=name, control_points=cp, width=width, crossing=crossing_mode)
    except ValueError as exc:
        raise MapImportError(f"crossing geometry refused: {exc}") from exc
    if crossing_mode == "overpass" and len(tr.crossings) != n_cross:
        raise MapImportError(
            f"found {len(tr.crossings)} crossing(s) on the centreline but {n_cross} at the "
            "junction; check --debug-png")
    warnings = validate_centerline(cp, width, allow_crossing=crossing_mode == "overpass")

    pads = []
    for box in boosts:
        if len(box) != 4:
            raise MapImportError("--boost needs x0,y0,x1,y1")
        xa, ya, xb, yb = (v / f for v in box)
        pa = to_world(np.array([[xa, ya]]))[0]
        pb = to_world(np.array([[xb, yb]]))[0]
        _, sa, _ = tr.project(pa)
        _, sb, _ = tr.project(pb)
        L = tr.length
        if (sb - sa) % L <= L / 2.0:
            a, b = sa, sa + (sb - sa) % L
        else:
            a, b = sb, sb + (sa - sb) % L
        fa, fb = a / L, b / L
        if fb - fa > 0.25:
            warnings.append(f"boost pad longer than 25% of the track ({fb - fa:.0%}); check --boost")
        if fb <= 1.0:
            pads.append((fa, fb))
        else:
            pads.append((fa, 1.0))
            pads.append((0.0, fb - 1.0))
    for pa_, pb_ in pads:
        if tr.zone_overlap(pa_ * tr.length, pb_ * tr.length):
            raise MapImportError(
                "a --boost pad overlaps an overpass crossing zone; move the pad onto one pass "
                "away from the junction")

    info.update(track=tr, m_per_px=m_per_px, width=width, width_source=width_src,
                clockwise=clockwise, warnings=warnings, length_m_actual=length_actual,
                pts_px=pts_px)

    track_json = {
        "format": FORMAT if crossing_mode == "forbid" else MAP_FORMAT_CROSSING,
        "name": name,
        "width": round(width, 3),
        "control_points": [[round(float(x), 3), round(float(y), 3)] for x, y in cp],
        "boost_pads_frac": [[round(a, 4), round(b, 4)] for a, b in pads],
        "source": {
            "image": Path(img_path).name,
            "sha256": sha,
            "image_size": [orig_w, orig_h],
            "m_per_px": round(m_per_px, 5),
            "length_m_target": float(length_m),
            "clockwise_mirrored": bool(clockwise),
            "options": {
                "mode": mode, "threshold": threshold, "invert": invert,
                "road_color": list(road_color) if road_color is not None else None,
                "tol": tol, "crop": list(crop) if crop is not None else None,
                "width_m": width_m, "width_source": width_src,
                "start": list(start) if start is not None else None,
                "boost": [list(b) for b in boosts], "max_side": max_side,
                "close_px": close_px, "open_px": open_px, "min_hole_frac": min_hole_frac,
                "outline_csv": str(outline_csv) if outline_csv is not None else None,
                **({"allow_crossing": True} if allow_crossing else {}),
            },
        },
        "warnings": warnings,
        "notes": "approximation imported from a user-captured screenshot",
    }
    if crossing_mode == "overpass":
        big = tr.n_points
        track_json["crossing"] = "overpass"
        # one entry per crossing, in Track.crossings order (under pass, bridge pass, angle)
        track_json["bridges_frac"] = [round(b / big, 6) for _, b, _ in tr.crossings]
        track_json["crossings"] = [
            {"frac_a": round(a / big, 6), "frac_b": round(b / big, 6),
             "angle_deg": round(ang, 2)}
            for a, b, ang in tr.crossings]
        track_json = {k_: track_json[k_] for k_ in
                      ("format", "name", "width", "crossing", "bridges_frac", "crossings",
                       "control_points", "boost_pads_frac", "source", "warnings", "notes")}
    return track_json, info


# ---------------------------------------------------------------- debug overlay
def _to_px(world: np.ndarray, m_per_px: float, clockwise: bool) -> np.ndarray:
    x = world[:, 0] / m_per_px
    if clockwise:
        x = -x
    return np.column_stack([x, -world[:, 1] / m_per_px])


def save_debug_png(img, debug_info: dict, path) -> Path:
    """Overlay: left = image with the road mask outline; right = image with the centreline
    (start dot, arrow), edges at the estimated width and boost pads. Matplotlib OO API."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 5.2), dpi=100)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    base = debug_info.get("img", img)
    for ax in (ax1, ax2):
        if base is not None:
            ax.imshow(base, origin="upper")
        ax.set_axis_off()
    mask = debug_info.get("mask")
    if mask is not None:
        edge = mask & ~_erode(mask, 1)
        r, c = np.nonzero(edge)
        ax1.scatter(c, r, s=1.5, c="red", marker="s", linewidths=0)
        ax1.set_title(f"mask outline; enclosed regions: {len(debug_info.get('holes', []))}")
    else:
        ax1.set_title("no mask")
    skel = debug_info.get("skel")
    if skel is not None:
        r, c = np.nonzero(skel)
        ax2.scatter(c, r, s=1.0, c="lime", marker="s", linewidths=0, alpha=0.6)
    tr = debug_info.get("track")
    m = debug_info.get("m_per_px")
    cw = bool(debug_info.get("clockwise", False))
    if tr is not None and m:
        cen = _to_px(tr.centerline, m, cw)
        ax2.plot(cen[:, 0], cen[:, 1], color="cyan", lw=1.2)
        ax2.plot(*_to_px(tr.left_edge, m, cw).T, color="yellow", lw=0.6, ls="--")
        ax2.plot(*_to_px(tr.right_edge, m, cw).T, color="yellow", lw=0.6, ls="--")
        for a, b in tr.boost_pads:
            s = np.linspace(a, b, 40)
            pts = _to_px(np.array([tr.point_at(x) for x in s]), m, cw)
            ax2.plot(pts[:, 0], pts[:, 1], color="orange", lw=4, alpha=0.7)
        sx, sy = cen[0]
        ax2.plot([sx], [sy], "o", color="magenta", ms=6)
        nx, ny = cen[min(len(cen) - 1, 8)]
        ax2.annotate("", xy=(nx, ny), xytext=(sx, sy),
                     arrowprops={"arrowstyle": "->", "color": "magenta", "lw": 2})
        ax2.set_title(f"centreline (cyan), start (magenta); {tr.length:.0f} m, "
                      f"width {tr.width:.1f} m, {len(debug_info.get('warnings', []))} warnings")
        if tr.crossings:
            # bridge pass (layer 1) orange dots, under pass blue dots, junction red crosses
            layer = np.asarray(tr.layer) == 1
            zone = np.asarray(tr.zone_mask) & ~layer
            for mask_, colour in ((zone, "deepskyblue"), (layer, "orange")):
                pts = _to_px(tr.centerline[mask_], m, cw)
                ax2.scatter(pts[:, 0], pts[:, 1], s=3, c=colour, marker="o", linewidths=0)
            for u, b, ang in tr.crossings:
                jx, jy = _to_px(tr.centerline[[u]], m, cw)[0]
                for ax in (ax1, ax2):
                    ax.plot([jx], [jy], "x", color="red", ms=11, mew=2.5)
            ax2.set_title(ax2.get_title() + f"; {len(tr.crossings)} overpass crossing(s), "
                          f"angle {tr.crossings[0][2]:.0f} deg (first)")
    else:
        ax2.set_title("centreline: not available (refused before the loop was built)")
    ax1.set_xlim(*ax2.get_xlim())
    ax1.set_ylim(*ax2.get_ylim())
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
