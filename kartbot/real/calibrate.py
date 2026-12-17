"""UNTESTED against the real game: calibration helpers for the minimap adapter.

Given one screenshot of the minimap, these helpers suggest the road HSV range, the kart pixel,
and px_per_m, then write an overlay for review and merge the result into a config file.

Assumption stated to the user at every calibration: the minimap rotates so that the kart points
up (kart_heading_rad = pi/2). If the minimap stays north-up, this adapter cannot work.

The GUI picker (pick_interactive) needs a display and matplotlib's interactive backend. It is
not tested here. The --no-gui path (calibrate_no_gui) is tested on synthetic images.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import shutil
from pathlib import Path

import numpy as np

from kartbot.real.overlay import render_overlay
from kartbot.real.perception import (
    PerceptionConfig,
    _kart_vec_to_world,
    _world_dir_to_px,
    frame_signals,
    obs_from_frame,
    road_mask_from_rgb,
    rgb_to_hsv,
)

DEFAULT_TRACK_WIDTH_M = 12.0          # a guess, labelled as such in the output
HSV_MARGIN = (5.0, 0.05, 0.05)        # hue degrees, saturation, value
PATCH_AHEAD_M = 3.0                   # the patch sits this far ahead of the kart
PATCH_HALF_M = 0.6                    # and has this half-width


class GuiUnavailable(RuntimeError):
    """Raised when the interactive picker cannot run (no display or no GUI backend)."""


# ------------------------------------------------------------- suggestions
def _range_from_selection(img: np.ndarray, sel: np.ndarray, margin) -> tuple[tuple, tuple]:
    """5th-95th percentile HSV range of the selected pixels, widened by margin (hue wraps at 360)."""
    hue, sat, val = rgb_to_hsv(img)
    h, s, v = hue[sel], sat[sel], val[sel]
    mh, ms, mv = margin
    p = lambda x: (float(np.percentile(x, 5)), float(np.percentile(x, 95)))  # noqa: E731
    h5, h95 = p(h)
    s5, s95 = p(s)
    v5, v95 = p(v)
    lo = ((h5 - mh) % 360.0, max(0.0, s5 - ms), max(0.0, v5 - mv))
    hi = ((h95 + mh) % 360.0, min(1.0, s95 + ms), min(1.0, v95 + mv))
    return tuple(round(x, 4) for x in lo), tuple(round(x, 4) for x in hi)


def suggest_hsv(frame: np.ndarray, kart_px, px_per_m: float, heading_rad: float = math.pi / 2,
                ahead_m: float = PATCH_AHEAD_M, half_m: float = PATCH_HALF_M,
                margin=HSV_MARGIN) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Suggest (hsv_lo, hsv_hi) from a square patch just ahead of the kart.

    The patch is taken on the road ahead, so it is road-coloured if the kart is on the road. The
    range is the 5th to 95th percentile of the patch, widened by `margin`. Hue wraps at 360.
    """
    img = np.asarray(frame, dtype=np.uint8)
    H, W = img.shape[:2]
    fwd = _world_dir_to_px(_kart_vec_to_world(np.array([1.0, 0.0]), heading_rad))
    centre = np.asarray(kart_px, dtype=float) + fwd * ahead_m * px_per_m
    rows, cols = np.mgrid[0:H, 0:W]
    half = half_m * px_per_m
    sel = ((cols + 0.5 - centre[0]) ** 2 + (rows + 0.5 - centre[1]) ** 2) <= half * half
    if not sel.any():
        raise ValueError("the patch ahead of the kart is outside the image; check --kart")
    return _range_from_selection(img, sel, margin)


ICON_PATCH_RADIUS_PX = 3.0    # disk around a static-minimap kart icon


def suggest_icon_hsv(frame: np.ndarray, icon_uv, radius_px: float = ICON_PATCH_RADIUS_PX,
                     margin=HSV_MARGIN) -> tuple[tuple, tuple]:
    """Suggest (icon_hsv_lo, icon_hsv_hi) from a small disk centred on the kart icon (u, v).

    Same percentile method as suggest_hsv. Caveat: a red icon sits at the hue wrap, and the
    percentile range does not wrap, so pick the range by eye in that case (see the README).
    """
    img = np.asarray(frame, dtype=np.uint8)
    H, W = img.shape[:2]
    rows, cols = np.mgrid[0:H, 0:W]
    sel = ((cols + 0.5 - icon_uv[0]) ** 2 + (rows + 0.5 - icon_uv[1]) ** 2) <= radius_px ** 2
    if not sel.any():
        raise ValueError("the icon disk is outside the image; check --icon")
    return _range_from_selection(img, sel, margin)


def px_per_m_from_width(width_px: float, track_width_m: float = DEFAULT_TRACK_WIDTH_M) -> float:
    if width_px <= 0 or track_width_m <= 0:
        raise ValueError("width_px and track_width_m must be positive")
    return float(width_px) / float(track_width_m)


def px_per_m_from_known_length(length_px: float, length_m: float) -> float:
    if length_px <= 0 or length_m <= 0:
        raise ValueError("length_px and length_m must be positive")
    return float(length_px) / float(length_m)


# ------------------------------------------------------------ config merge
def merge_config(config_path: str | Path, updates: dict, *, stamp: str | None = None) -> tuple[Path, Path | None]:
    """Deep-merge `updates` into the JSON config at config_path.

    The existing file is copied to <name>.bak-<UTC stamp>.json first. Keys starting with "_"
    (comments) are kept. Returns (config path, backup path or None).
    """
    path = Path(config_path)
    stamp = stamp or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = None
    if path.exists():
        backup = path.with_name(f"{path.stem}.bak-{stamp}{path.suffix}")
        shutil.copy2(path, backup)
        cfg = json.loads(path.read_text(encoding="utf-8"))
    else:
        cfg = {}
    _deep_update(cfg, updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path, backup


def _deep_update(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v


# ------------------------------------------------------------ no-GUI path
def parse_xywh(text: str) -> tuple[int, int, int, int]:
    parts = [int(float(x)) for x in text.split(",")]
    if len(parts) != 4:
        raise ValueError("expected x,y,w,h")
    return tuple(parts)  # type: ignore[return-value]


def parse_uv(text: str) -> tuple[float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 2:
        raise ValueError("expected u,v")
    return parts[0], parts[1]


def calibrate_no_gui(image: np.ndarray, *, kart_px, width_px: float | None = None,
                     track_width_m: float = DEFAULT_TRACK_WIDTH_M,
                     known_length_px: float | None = None, known_length_m: float | None = None,
                     roi: tuple[int, int, int, int] | None = None,
                     hsv_lo=None, hsv_hi=None, heading_rad: float = math.pi / 2,
                     out_prefix: str | Path, config_path: str | Path | None = None,
                     stamp: str | None = None, extra_updates: dict | None = None) -> dict:
    """Calibrate from one image without a GUI. Writes <out_prefix>_overlay.png and, when
    config_path is given, merges the perception values into that config (with a backup).

    roi is (x, y, w, h) in image coordinates. kart_px is in the coordinates of the ROI crop,
    which is the perception frame the config describes.
    """
    img = np.asarray(image, dtype=np.uint8)
    if roi is not None:
        x, y, w, h = roi
        img = img[y:y + h, x:x + w]
    if (width_px is None) == (known_length_px is None):
        raise ValueError("give exactly one of width_px or known_length_px/known_length_m")
    if width_px is not None:
        ppm = px_per_m_from_width(width_px, track_width_m)
        scale_note = (f"px_per_m = width_px / track_width_m = {width_px:.1f} / {track_width_m:.2f}"
                      " (track width is a guess unless you measured it)")
    else:
        if known_length_m is None:
            raise ValueError("known_length_px needs known_length_m")
        ppm = px_per_m_from_known_length(known_length_px, known_length_m)
        scale_note = f"px_per_m from a known length of {known_length_m} m"
    kart = (float(kart_px[0]), float(kart_px[1]))
    if hsv_lo is None or hsv_hi is None:
        lo, hi = suggest_hsv(img, kart, ppm, heading_rad)
        hsv_source = "suggested from a patch ahead of the kart"
    else:
        lo, hi = tuple(hsv_lo), tuple(hsv_hi)
        hsv_source = "given on the command line"
    cfg = PerceptionConfig(hsv_road_lo=lo, hsv_road_hi=hi, kart_px=kart, px_per_m=ppm,
                           kart_heading_rad=heading_rad)
    mask = road_mask_from_rgb(img, cfg.hsv_road_lo, cfg.hsv_road_hi)
    obs = obs_from_frame(img, cfg, speed=0.0, mask=mask)
    on_road, road_frac = frame_signals(mask, cfg)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    overlay = render_overlay(img, cfg, mask, obs, keys=None, on_road=on_road,
                             road_frac=road_frac, speed=0.0)
    from matplotlib.image import imsave
    overlay_path = out_prefix.with_name(out_prefix.name + "_overlay.png")
    imsave(overlay_path, overlay)

    updates = {"perception": cfg.to_dict(), **(extra_updates or {})}
    config_out = backup = None
    if config_path is not None:
        config_out, backup = merge_config(config_path, updates, stamp=stamp)
    else:
        snippet = out_prefix.with_name(out_prefix.name + "_perception.json")
        snippet.write_text(json.dumps(updates, indent=2) + "\n", encoding="utf-8")
        config_out = snippet

    return {
        "perception": cfg.to_dict(),
        "scale_note": scale_note,
        "hsv_source": hsv_source,
        "on_road": bool(on_road),
        "road_frac": float(road_frac),
        "overlay": str(overlay_path),
        "config": str(config_out),
        "backup": str(backup) if backup else None,
        "assumption": "minimap rotates and the kart points up (kart_heading_rad = pi/2)",
    }


# ------------------------------------------------------------ GUI path
def pick_interactive(image: np.ndarray) -> dict:
    """Interactive picker. UNTESTED here: needs a display.

    1. drag a rectangle around the minimap (ROI, image coordinates);
    2. click the kart marker, then the two road edges across the width (crop coordinates).
    Returns {"roi": (x, y, w, h), "kart": (u, v), "width_px": float}. Raises GuiUnavailable.
    """
    import matplotlib
    if not _has_display() or matplotlib.get_backend().lower() in (
            "agg", "pdf", "svg", "ps", "template", "cairo"):
        raise GuiUnavailable("no interactive display; use --no-gui with --roi, --kart, --width-px")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RectangleSelector

    result: dict = {}
    fig, ax = plt.subplots()
    ax.imshow(image)
    ax.set_title("drag a rectangle around the minimap, then close the window")

    def on_select(press, release):
        x0, x1 = sorted([int(press.xdata), int(release.xdata)])
        y0, y1 = sorted([int(press.ydata), int(release.ydata)])
        result["roi"] = (x0, y0, x1 - x0, y1 - y0)

    selector = RectangleSelector(ax, on_select, useblit=False, button=[1])  # noqa: F841
    plt.show()
    if "roi" not in result or result["roi"][2] < 2 or result["roi"][3] < 2:
        raise GuiUnavailable("no ROI selected")
    x, y, w, h = result["roi"]
    crop = np.asarray(image)[y:y + h, x:x + w]

    fig, ax = plt.subplots()
    ax.imshow(crop)
    ax.set_title("click the kart, then the two road edges across the width")
    plt.draw()
    clicks = plt.ginput(3, timeout=0)
    plt.close(fig)
    if len(clicks) < 3:
        raise GuiUnavailable("need three clicks: the kart, then the two road edges")
    (ku, kv), (au, av), (bu, bv) = clicks[0], clicks[1], clicks[2]
    result["kart"] = (float(ku), float(kv))
    result["width_px"] = float(math.hypot(bu - au, bv - av))
    return result


def _has_display() -> bool:
    import os
    import sys
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
