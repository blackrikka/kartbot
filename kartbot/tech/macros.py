"""Macro library: timed key sequences for the technique physics.

A macro is a list of control steps. A control step (dt_ctrl, 4 substeps) is a 4-tuple of `Tpl`,
one template per substep. Every macro is aligned to control steps, so a driver can decide again
at every control-step boundary on a fresh observation.

`Tpl.arrow` is one of:
    "pp"    steer arrows by sigma-delta PWM of the pursuit steer (the driver supplies it)
    "left"  / "right"  explicit arrow held
    "none"  no arrow

Timing values (hold lengths, gaps, tap spacing) are chosen against the GUESSED physics values in
kartbot/tech/params.py: the swallow window (t_swallow), the instant-boost window (w_ib), and the
boost durations. The explicit arrows matter: an arrow that rises while Shift is up in SLIDE is a
drag tap, and holding an arrow in SLIDE yaws the kart at full rate, so macros set them on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

SUB = 4  # substeps per control step (TechParams.n_sub default)


@dataclass(frozen=True)
class Tpl:
    up: bool = False
    up2: bool = False
    down: bool = False
    drift: bool = False
    boost: bool = False
    arrow: str = "none"


ControlStep = tuple  # 4-tuple of Tpl
Macro = list         # list of ControlStep


def side_arrow(side: int) -> str:
    """Arrow for a drift side: +1 left, -1 right."""
    return "left" if side > 0 else "right"


def all_substeps(t: Tpl) -> ControlStep:
    return (t,) * SUB


def cs_steps(n: int, t: Tpl) -> Macro:
    return [all_substeps(t) for _ in range(n)]


def drift_hold(side: int, n_cs: int, up: bool = True) -> Macro:
    """Shift held for n_cs control steps. The first step carries the drift-side arrow explicitly
    (a Shift press needs a nonzero steer); later steps steer by pursuit PWM."""
    if n_cs < 1:
        raise ValueError("drift_hold needs at least one control step")
    first = all_substeps(Tpl(up=up, drift=True, arrow=side_arrow(side)))
    return [first] + cs_steps(n_cs - 1, Tpl(up=up, drift=True, arrow="pp"))


def drift_release(n_cs: int = 1, up: bool = True) -> Macro:
    """Shift released; the side arrow is let go so the slide does not yaw."""
    return cs_steps(n_cs, Tpl(up=up, arrow="none"))


def instant_boost_fire() -> Macro:
    """Release and re-press the forward key within one control step (SLIDE, no Shift). The
    release cuts a running boost, so use link_fire() when one is running."""
    return [(Tpl(up=False), Tpl(up=True), Tpl(up=True), Tpl(up=True))]


def link_fire() -> Macro:
    """Press up2 while up stays held: a link extends a running instant boost."""
    return [all_substeps(Tpl(up=True, up2=True))]


def drag_taps(n_taps: int, side: int, gap_cs: int = 1) -> Macro:
    """Drag taps in SLIDE: release the drift-side arrow, then press it again (one tap)."""
    out: Macro = []
    for _ in range(n_taps):
        out.append(all_substeps(Tpl(up=True, arrow="none")))
        out.append(all_substeps(Tpl(up=True, arrow=side_arrow(side))))
        out += cs_steps(gap_cs, Tpl(up=True, arrow="none"))
    return out


def start_boost() -> Macro:
    """Forward key pressed in the start window (driver checks the window)."""
    return [all_substeps(Tpl(up=True, arrow="pp"))]


def wait(up: bool = False) -> Macro:
    """One control step with no arrows (countdown or swallow wait)."""
    return [all_substeps(Tpl(up=up, arrow="none"))]


def booster_key() -> Macro:
    """Booster key for one substep (rising edge consumes a booster), then released."""
    return [(Tpl(boost=True), Tpl(), Tpl(), Tpl())]


def newcut_straight(side: int, flips: int = 2, cs_per_side: int = 6) -> Macro:
    """Straight-line new cutting: Shift held and the arrow flipped `flips` times; each flip is a
    new cut with a speed-dependent gauge bonus. Flips are cs_per_side control steps apart
    (6 = 0.3 s, past t_swallow = 0.25 s; a closer flip is swallowed). Ends with Shift released."""
    out: Macro = drift_hold(side, 1)
    s = side
    for _ in range(flips):
        s = -s
        out += cs_steps(cs_per_side, Tpl(up=True, drift=True, arrow=side_arrow(s)))
    out += drift_release(1)
    return out
