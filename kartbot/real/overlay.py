"""UNTESTED against the real game: debug overlay for one frame (calibration and dry-run review).

Four panels, rendered with the Agg canvas so no display is needed:
  1. the frame with the ROI border, the kart marker and the on-road ring
  2. the road mask (white = road), with the kart marker outlined
  3. the ray fan (9 rays) and the centreline points, in pixels
  4. a text box: Observation values, on_road, road_frac, speed, action, keys, watchdog

Nothing here touches the keyboard or the screen. Input is arrays and plain values.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from kartbot.real.perception import (
    RAY_ANGLES_REL,
    PerceptionConfig,
    _kart_point_px,
    frame_signals,
    marker_disk,
)
from kartbot.types import RAY_MAX, Action, Observation


def _ray_ends(obs: Observation, cfg: PerceptionConfig) -> np.ndarray:
    """Pixel end points of the 9 rays, as an (N, 2) array (u, v)."""
    origin = np.asarray(cfg.kart_px, dtype=float)
    angles = cfg.kart_heading_rad + RAY_ANGLES_REL
    lengths = np.asarray(obs.rays, dtype=float) * RAY_MAX * cfg.px_per_m
    dirs = np.column_stack([np.cos(angles), -np.sin(angles)])
    return origin + dirs * lengths[:, None]


def render_overlay(frame: np.ndarray, cfg: PerceptionConfig, mask: np.ndarray, obs: Observation,
                   action: Action | None = None, keys=None, *, on_road: bool | None = None,
                   road_frac: float | None = None, speed: float | None = None,
                   watchdog: str | None = None) -> np.ndarray:
    """RGB uint8 image (H, W, 3) of the four panels described above."""
    frame = np.asarray(frame, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if on_road is None or road_frac is None:
        on_road, road_frac = frame_signals(mask, cfg)
    action = action or Action()
    keys = sorted(keys) if keys else []
    kart = (float(cfg.kart_px[0]), float(cfg.kart_px[1]))
    r = cfg.kart_marker_radius_px

    fig = Figure(figsize=(11, 8), dpi=100, facecolor="white")
    ax1, ax2 = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)
    ax3, ax4 = fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)

    H, W = frame.shape[:2]
    ax1.imshow(frame, interpolation="nearest")
    ax1.add_patch(Circle(kart, r, fill=False, edgecolor="magenta", linewidth=1.5))
    ax1.add_patch(Circle(kart, r + 2.0, fill=False, edgecolor="cyan", linestyle="--"))
    ax1.set_title("frame (ROI crop): kart magenta, on-road ring cyan")

    ax2.imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    disk = marker_disk(mask.shape, cfg)
    ax2.contour(disk.astype(float), levels=[0.5], colors="magenta", linewidths=1.0)
    ax2.set_title(f"road mask, road_frac {road_frac:.3f}")

    ax3.imshow(mask, cmap="gray", vmin=0, vmax=1, alpha=0.4, interpolation="nearest")
    ends = _ray_ends(obs, cfg)
    for end in ends:
        ax3.plot([kart[0], end[0]], [kart[1], end[1]], color="orange", linewidth=1.0)
    ahead = np.asarray(obs.centerline_ahead, dtype=float)
    if np.any(ahead):
        pts = np.array([_kart_point_px(p, kart, cfg.kart_heading_rad, cfg.px_per_m)
                        for p in ahead])
        ax3.plot(pts[:, 0], pts[:, 1], "o-", color="deepskyblue", markersize=4)
    ax3.plot([kart[0]], [kart[1]], "+", color="magenta", markersize=10)
    ax3.set_xlim(0, W)
    ax3.set_ylim(H, 0)
    ax3.set_title("rays (orange) and centreline (blue)")

    ax4.axis("off")
    lines = [
        f"on_road: {on_road}",
        f"road_frac: {road_frac:.3f}",
        f"speed: {obs.speed if speed is None else speed:.2f} m/s",
        f"heading_error: {obs.heading_error:+.3f} rad",
        f"lateral_offset: {obs.lateral_offset:+.3f}",
        f"rays (m): " + " ".join(f"{x:.1f}" for x in np.asarray(obs.rays) * RAY_MAX),
        f"action: steer {action.steer:+.2f}  throttle {action.throttle:+.2f}",
        f"        drift {action.drift}  boost {action.boost}",
        f"keys held: {', '.join(keys) if keys else '-'}",
        f"watchdog: {watchdog or '-'}",
        f"kart_px: ({kart[0]:.1f}, {kart[1]:.1f})  px_per_m: {cfg.px_per_m:.2f}",
        f"heading: {math.degrees(cfg.kart_heading_rad):.1f} deg (kart points up at 90)",
    ]
    ax4.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", family="monospace",
             fontsize=9, transform=ax4.transAxes)

    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return buf
