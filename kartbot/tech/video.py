"""Animated view of the technique physics: the kart on the track with a HUD, rendered with
matplotlib and encoded to MP4 by ffmpeg.

Usage:
    python -m kartbot.tech.video --track village_elevated_rush --driver tech_rule \
        --out media/tech_village_elevated_rush.mp4
    python -m kartbot.tech.video --track village_elevated_rush --driver options \
        [--model models/es_tech_options.npz] --out media/tech_village_options.mp4

The HUD shows: drift state (GRIP / DRIFT / SLIDE, side), speed, slip angle, drift gauge and
boosters, momentum T (signed by side), the instant-boost window and running instant boost,
the boost timer, and the technique label(s) active at this time (from kartbot.tech.stats).

ALL technique values come from kartbot/tech/params.py and are GUESSES; this is a plausible
model, not the game's physics. The video shows the model, not the game.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from kartbot.drivers.tech_option import DEFAULT_OPTIONS_MODEL, OptionDriver  # noqa: E402
from kartbot.drivers.tech_rule import TechRuleDriver  # noqa: E402
from kartbot.tech.env import TechKartEnv  # noqa: E402
from kartbot.tech.keys import KeyDriver  # noqa: E402
from kartbot.tech.physics import DRIFT, GRIP, SLIDE  # noqa: E402
from kartbot.tech.stats import classify  # noqa: E402
from kartbot.tracks import get_track  # noqa: E402

NOTE = "GUESSED technique physics, not the game's physics (values: kartbot/tech/params.py)"
KMH_PER_MS = 1.0 / 0.15         # plan scale: 0.15 m/s per game km/h
CAMERA_HALF = 38.0              # m, half width of the map window around the kart
TRAIL_CS = 60                   # control steps of trail shown (3 s at 20 Hz)
INSTANT_SHOW_S = 0.3            # s an instantaneous event stays in the label
MODE_COLOUR = {GRIP: "#7f8c8d", DRIFT: "#e67e22", SLIDE: "#8e44ad"}
LABEL_TEXT = {
    "drift_short": "short drift", "drift_optimised": "optimised drift",
    "drift_full": "full drift", "instant_boost": "instant boost", "link": "link (up2)",
    "rapid_fire": "rapid-fire drift", "drag": "drag / tapping", "cutting": "cutting",
    "new_cutting": "new cutting", "start_boost": "start boost", "spin": "spin",
    "momentum": "momentum", "double_drift": "double drift", "booster": "booster",
    "short_full": "short-full", "full_short": "full-short", "short_short_full": "short-short-full",
    "two_drift_three_ib": "2 drifts + 3 IB", "rapid_drag": "rapid drag",
}
# which labels win the headline when several are active (most specific first)
PRIORITY = ("start_boost", "link", "instant_boost", "rapid_fire", "new_cutting", "cutting",
            "rapid_drag", "drag", "drift_full", "drift_optimised", "drift_short", "double_drift",
            "booster")


def record_episode(track: str, driver, seed: int = 0, countdown_s: float = 1.0):
    """Run one episode on TechKartEnv. Returns (env, states, events, info)."""
    env = TechKartEnv(get_track(track), seed=seed, countdown_s=countdown_s)
    obs, info = env.reset(seed=seed)
    driver.reset()
    key = isinstance(driver, KeyDriver)
    states, events = [], []
    done = False
    while not done:
        action = driver.act_keys(obs) if key else driver.act(obs)
        obs, _, term, trunc, info = env.step(action)
        events.extend(info["tech_events"])
        states.append(info["tech_state"])
        done = term or trunc
    return env, states, events, info


def active_labels(occ, t: float) -> list[str]:
    """Technique labels active at GO-relative time t, most specific first (no booster)."""
    live = []
    for o in occ:
        if o.name == "booster":
            continue
        end = o.t1 if (o.t1 - o.t0) >= 0.05 else o.t0 + INSTANT_SHOW_S
        if o.t0 - 1e-9 <= t <= end:
            live.append(o.name)
    live = sorted(set(live), key=lambda n: PRIORITY.index(n) if n in PRIORITY else 99)
    return live


def _draw_map(ax, track, st, trail_xy, trail_modes, occ_label: str, cam: np.ndarray) -> None:
    ax.plot(track.left_edge[:, 0], track.left_edge[:, 1], color="0.55", lw=1.0)
    ax.plot(track.right_edge[:, 0], track.right_edge[:, 1], color="0.55", lw=1.0)
    for a, b in track.boost_pads:
        s = np.linspace(a, b, 60)
        pts = np.array([track.point_at(x) for x in s])
        ax.plot(pts[:, 0], pts[:, 1], color="#f39c12", lw=5, alpha=0.4, solid_capstyle="butt")
    if trail_xy:
        tr = np.asarray(trail_xy)
        ax.scatter(tr[:, 0], tr[:, 1], s=6, c=[MODE_COLOUR[m] for m in trail_modes], zorder=3)
    # kart: triangle along the heading, velocity arrow along the motion heading
    c, s_ = np.cos(st.heading), np.sin(st.heading)
    p = np.array([st.x, st.y])
    nose = p + 2.2 * np.array([c, s_])
    left = p + 1.3 * np.array([-s_, c]) - 0.9 * np.array([c, s_])
    right = p - 1.3 * np.array([-s_, c]) - 0.9 * np.array([c, s_])
    ax.add_patch(Polygon([nose, left, right], closed=True,
                         color=MODE_COLOUR[st.mode], zorder=5))
    vm = np.array([np.cos(st.motion_heading), np.sin(st.motion_heading)])
    ax.plot([p[0], p[0] + 0.25 * st.speed * vm[0]], [p[1], p[1] + 0.25 * st.speed * vm[1]],
            color="#2c3e50", lw=2.0, zorder=4)
    ax.set_xlim(cam[0] - CAMERA_HALF, cam[0] + CAMERA_HALF)
    ax.set_ylim(cam[1] - CAMERA_HALF, cam[1] + CAMERA_HALF)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.02, 0.97, occ_label, transform=ax.transAxes, va="top", ha="left",
            fontsize=15, fontweight="bold", color="#2c3e50",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))


def _bar(ax, y: float, frac: float, colour: str, label: str, value_text: str) -> None:
    ax.text(0.04, y + 0.045, label, fontsize=10, va="bottom", color="#2c3e50")
    ax.text(0.96, y + 0.045, value_text, fontsize=10, va="bottom", ha="right", color="#2c3e50")
    ax.add_patch(Rectangle((0.04, y), 0.92, 0.035, fc="0.9", ec="0.6"))
    frac = float(np.clip(frac, 0.0, 1.0))
    ax.add_patch(Rectangle((0.04, y), 0.92 * frac, 0.035, fc=colour, ec="none"))


def _draw_hud(ax, st, p, t_go: float, label_text: str, countdown: bool) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.04, 0.97, "Technique HUD", fontsize=14, fontweight="bold", va="top")
    t_txt = (f"countdown {-t_go:4.2f} s" if countdown else f"t = {t_go:6.2f} s since GO")
    ax.text(0.04, 0.915, t_txt, fontsize=10, va="top", color="0.3")
    colour = MODE_COLOUR[st.mode]
    side = {1: "left", -1: "right"}.get(st.drift_side, "-")
    mode_txt = st.mode if st.mode == GRIP else f"{st.mode} ({side}, Shift {st.shift_t:4.2f} s)"
    ax.add_patch(Rectangle((0.04, 0.84), 0.035, 0.035, fc=colour, ec="none"))
    ax.text(0.09, 0.8575, f"Drift state: {mode_txt}", fontsize=10.5, va="center")
    ax.text(0.04, 0.775, "Technique now:", fontsize=10, va="center", color="0.3")
    ax.text(0.04, 0.72, label_text, fontsize=15, fontweight="bold", va="center", color="#c0392b")
    kmh = st.speed * KMH_PER_MS
    ax.text(0.04, 0.665, f"Speed {kmh:5.0f} km/h ({st.speed:4.1f} m/s)   "
            f"slip {np.degrees(st.beta):+5.1f} deg", fontsize=10, va="center")
    _bar(ax, 0.53, st.gauge, "#27ae60", "Drift gauge",
         f"{st.gauge:.2f}   boosters {st.boosters}/{p.max_boosters}")
    # momentum T: bar grows left (+) or right (-) from the centre
    t_frac = min(1.0, st.tan / p.tan_max)
    ax.text(0.04, 0.455, "Momentum T", fontsize=10, va="bottom", color="#2c3e50")
    ax.text(0.96, 0.455, f"T = {st.tan:.2f} ({'left' if st.tan_side > 0 else 'right'})",
            fontsize=10, va="bottom", ha="right", color="#2c3e50")
    ax.add_patch(Rectangle((0.04, 0.42), 0.92, 0.03, fc="0.9", ec="0.6"))
    w = 0.46 * t_frac
    x0 = 0.5 - w if st.tan_side > 0 else 0.5          # left-side momentum grows left
    ax.add_patch(Rectangle((x0, 0.42), w, 0.03, fc="#2980b9", ec="none"))
    ax.plot([0.5, 0.5], [0.415, 0.455], color="0.3", lw=1)
    # instant-boost window (pending) and running instant boost
    win = st.windows[0] if st.windows else 0.0
    _bar(ax, 0.335, win / p.w_ib, "#f1c40f", "Instant-boost window",
         f"{win:4.2f} s" if win > 0 else "closed")
    _bar(ax, 0.245, st.ib_t / p.t_ib, "#e74c3c", "Instant boost running",
         f"{st.ib_t:4.2f} s" if st.ib_t > 0 else "off")
    _bar(ax, 0.155, st.boost_t / p.boost_duration, "#16a085", "Booster / start boost timer",
         f"{st.boost_t:4.2f} s" if st.boost_t > 0 else "off")
    ax.text(0.04, 0.06, NOTE, fontsize=7.2, color="0.35", va="bottom", wrap=True)


def render(track: str, driver, out: Path, seed: int = 0, countdown_s: float = 1.0,
           fps: int = 20, dpi: int = 100, still: Path | None = None,
           still_frame: int | None = None) -> dict:
    """Run the driver on the track and write the MP4 (and optionally one still PNG)."""
    env, states, events, info = record_episode(track, driver, seed=seed,
                                               countdown_s=countdown_s)
    p = env.tech_params
    occ = classify(events, p, countdown_s)
    tr = env.track
    fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)
    ax_map = fig.add_axes([0.01, 0.02, 0.62, 0.96])
    ax_hud = fig.add_axes([0.66, 0.02, 0.33, 0.96])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, metadata={"title": f"kartbot technique view {track}"})
    n = len(states)

    def draw(i: int) -> None:
        st = states[i]
        t_go = st.t - countdown_s
        ax_map.cla()
        ax_hud.cla()
        recent = states[max(0, i - TRAIL_CS + 1):i + 1]
        trail_xy = [(q.x, q.y) for q in recent]
        trail_modes = [q.mode for q in recent]
        labels = active_labels(occ, t_go)
        label_text = " + ".join(LABEL_TEXT.get(x, x) for x in labels[:2]) or "none"
        cam = np.array([st.x, st.y])
        _draw_map(ax_map, tr, st, trail_xy, trail_modes, label_text, cam)
        _draw_hud(ax_hud, st, p, t_go, label_text, countdown=st.race_t < 0.0
                  and countdown_s > 0.0)

    fig.patch.set_facecolor("white")
    with writer.saving(fig, str(out), dpi):
        for i in range(n):
            draw(i)
            writer.grab_frame()
    if still is not None:
        i = min(max(0, still_frame if still_frame is not None else n // 2), n - 1)
        draw(i)
        Path(still).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(still, dpi=dpi)
    plt.close(fig)
    return {"path": str(out), "frames": n, "finished": bool(info["finished"]),
            "lap_time": float(info["t"]) if info["finished"] else None,
            "techniques": sorted({o.name for o in occ})}


def _driver(name: str, model: Path | None):
    if name == "tech_rule":
        return TechRuleDriver()
    if name == "options":
        return OptionDriver.from_npz(model or DEFAULT_OPTIONS_MODEL)
    raise ValueError(f"unknown driver {name!r} (tech_rule or options)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render a technique-physics episode as MP4.")
    ap.add_argument("--track", required=True)
    ap.add_argument("--driver", choices=["tech_rule", "options"], default="tech_rule")
    ap.add_argument("--model", type=Path, default=None,
                    help="option policy .npz (driver options; default models/es_tech_options.npz)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--countdown-s", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--still", type=Path, default=None, help="also save one frame as PNG")
    ap.add_argument("--still-frame", type=int, default=None)
    args = ap.parse_args(argv)
    res = render(args.track, _driver(args.driver, args.model), args.out, seed=args.seed,
                 countdown_s=args.countdown_s, fps=args.fps, still=args.still,
                 still_frame=args.still_frame)
    print(f"wrote {res['path']} ({res['frames']} frames, finished={res['finished']}, "
          f"lap_time={res['lap_time']}, techniques={res['techniques']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
