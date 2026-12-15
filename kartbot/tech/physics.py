"""Technique physics: drift states, gauge, momentum T, instant boost, cutting, drag, link,
regrip loss, start boost and spin, driven by per-substep key states.

ALL numeric values come from kartbot.tech.params and are GUESSES (docs/TECH_PLAN.md). This is a
plausible model of the techniques, not the game's physics; real-game timing is unverified.

State machine (per physics substep, dt = dt_ctrl / n_sub):
  GRIP   no drift. Shift pressed with an arrow held -> DRIFT (kind "fresh").
  DRIFT  Shift held. Yaw is boosted, grip is low, slip builds, gauge and momentum T build.
         Releasing Shift (or falling below drift_v_min) -> SLIDE. This is the drift end:
         it is classified (short / optimised / full) and, unless short with slip below beta_ib,
         opens an instant-boost window.
         Last-pressed arrow changing to the opposite side while Shift is held -> DRIFT again
         with a new side (kind "newcut"; entry kick, speed-dependent gauge bonus).
  SLIDE  Shift released, grip 5. Drag taps (drift-side arrow pressed) reset the escape
         reference and kick the slip. Opposite arrow pressed -> GRIP (regrip). Slip below
         beta_end or speed falling dv_esc below the escape reference -> GRIP. Shift pressed
         again with an arrow: opposite side = "cut" (counter-drift), same side = "resume".
         Starts within t_swallow of the previous start are logged "swallowed" and do nothing.

Stated deviation from the plan: the plan writes the SLIDE end as "v >= v_esc" with
v_esc = v + dv_esc. Taken literally, a drag tap (which adds speed) would end the slide at once.
Here the escape reference is v - dv_esc and the slide ends when v <= reference, i.e. the kart
has lost dv_esc of speed since the last release or tap.

Events are TechEvent(kind, t, data), t in s since reset. Kinds: drift_start (data.kind =
fresh|cut|newcut|resume; data.tan = momentum carried in), swallowed, drift_end (cls, duration,
beta_max, gauge), regrip (cause), drag_tap (kkeul), ib_fire (key, link), boost_use,
start_boost, spin, spin_end (duration, reason).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kartbot.physics import KartState, wrap_angle
from kartbot.tech.keys import NEUTRAL, KeyAction, KeyState, rollover_step, steer_of
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams

GRIP = "GRIP"
DRIFT = "DRIFT"
SLIDE = "SLIDE"

CLS_SHORT = "short"
CLS_OPTIMISED = "optimised"
CLS_FULL = "full"

NEVER = 1e9


@dataclass(frozen=True)
class TechEvent:
    kind: str
    t: float
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TechState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    motion_heading: float = 0.0
    t: float = 0.0                 # s since reset
    race_t: float = NEVER        # s since GO (negative during the countdown); default: long after GO
    start_used: bool = False
    mode: str = GRIP
    drift_side: int = 0           # +1 left, -1 right; side of the current or last drift
    shift_t: float = 0.0          # s Shift held in the current drift hold
    t_drift: float = 0.0          # s since the current drift (per drift) began
    t_since_start: float = NEVER # s since the previous drift start (for swallowing)
    beta_max: float = 0.0         # rad, max |slip| since the current drift began
    drift_gauge: float = 0.0      # gauge gained during the current Shift hold
    v_esc: float = 0.0            # m/s, SLIDE escape reference
    tan: float = 0.0              # momentum T, >= 0
    tan_side: int = 0             # side the momentum points to
    gauge: float = 0.0            # [0, 1]
    boosters: int = 0            # 0..max_boosters
    boost_t: float = 0.0          # s remaining of booster / start boost
    windows: tuple[float, ...] = ()  # remaining instant-boost windows, oldest first
    ib_t: float = 0.0             # s remaining of a running instant boost
    kkeul_t: float = 0.0          # s remaining of drag-tap acceleration
    regrip_t: float = 0.0         # s remaining of the regrip speed-loss window
    entry_t: float = 0.0          # s remaining of the entry kick
    spin: bool = False
    spin_t: float = 0.0           # s since the current spin began
    arrow_order: tuple[str, ...] = ()
    steer_dir: int = 0
    prev_keys: KeyState = NEUTRAL

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    # Legacy names read by KartEnv._observe: the gauge is the drift charge, and a booster or
    # start boost counts as boost_timer.
    @property
    def drift_charge(self) -> float:
        return self.gauge

    @property
    def boost_timer(self) -> float:
        return self.boost_t

    @property
    def beta(self) -> float:
        """Signed slip angle, heading minus velocity direction; positive = left."""
        return wrap_angle(self.heading - self.motion_heading)

    @classmethod
    def from_kart(cls, st: KartState, race_t: float = NEVER) -> TechState:
        return cls(x=st.x, y=st.y, heading=st.heading, speed=st.speed,
                   motion_heading=st.motion_heading, race_t=race_t)


def _g(v: float, p: TechParams) -> float:
    """Speed weight for gauge: 0 at g_v_lo, 1 at g_v_hi."""
    return min(1.0, max(0.0, (v - p.g_v_lo) / (p.g_v_hi - p.g_v_lo)))


def _add_gauge(gauge: float, boosters: int, amount: float, p: TechParams) -> tuple[float, int]:
    gauge += amount
    while gauge >= 1.0:
        if boosters >= p.max_boosters:
            return 1.0, boosters
        boosters += 1
        gauge -= 1.0
    return gauge, boosters


def step_tech(state: TechState, keys: KeyState, params: TechParams = DEFAULT_TECH_PARAMS,
              offtrack: bool = False, on_pad: bool = False) -> tuple[TechState, list[TechEvent]]:
    """Advance the kart by one physics substep (params.dt) under `keys`."""
    p = params
    dt = p.dt
    ev: list[TechEvent] = []
    prev = state.prev_keys

    def rise(name: str) -> bool:
        return bool(getattr(keys, name)) and not bool(getattr(prev, name))

    fwd = keys.forward
    fall_fwd = prev.forward and not fwd
    rise_fwd = "up" if rise("up") else ("up2" if rise("up2") else None)

    order = rollover_step(state.arrow_order, keys.left, keys.right)
    sdir = steer_of(order)
    steer_changed = sdir != state.steer_dir

    t = state.t + dt
    race = state.race_t + dt
    tsl = state.t_since_start + dt
    v = state.speed
    heading = state.heading
    motion = state.motion_heading
    x, y = state.x, state.y

    mode = state.mode
    side = state.drift_side
    shift_t = state.shift_t
    t_drift = state.t_drift
    beta_max = state.beta_max
    drift_gauge = state.drift_gauge
    v_esc = state.v_esc
    tan = state.tan
    tan_side = state.tan_side
    gauge = state.gauge
    boosters = state.boosters
    boost_t = max(0.0, state.boost_t - dt)
    windows = tuple(w - dt for w in state.windows if w - dt > 0.0)
    ib_t = state.ib_t
    kkeul_t = max(0.0, state.kkeul_t - dt)
    regrip_t = max(0.0, state.regrip_t - dt)
    entry_t = max(0.0, state.entry_t - dt)
    spin = state.spin
    spin_t = state.spin_t + dt if state.spin else 0.0
    start_used = state.start_used
    regrip_cause = None

    def beta_now() -> float:
        return wrap_angle(heading - motion)

    def end_spin(reason: str) -> None:
        nonlocal spin, spin_t
        if spin:
            ev.append(TechEvent("spin_end", t, {"duration": spin_t, "reason": reason}))
        spin = False
        spin_t = 0.0

    # 1. Drift end: Shift released, or speed too low to keep drifting.
    if mode == DRIFT and (not keys.drift or v < p.drift_v_min):
        b = beta_now()
        b_max = max(beta_max, abs(b))
        if shift_t < p.t_short:
            cls = CLS_SHORT
        elif b_max < p.beta_opt:
            cls = CLS_OPTIMISED
        else:
            cls = CLS_FULL
        ev.append(TechEvent("drift_end", t, {
            "cls": cls, "duration": shift_t, "beta_max": b_max, "gauge": drift_gauge,
        }))
        if cls != CLS_SHORT and b_max >= p.beta_ib:
            windows = (windows + (p.w_ib,))[-p.max_windows:]
        mode = SLIDE
        v_esc = v - p.dv_esc
        end_spin("drift_end")

    # 2. Drift start candidates (rising Shift with an arrow, or arrow change while Shift held).
    cand = None
    if keys.drift and sdir != 0 and v >= p.drift_v_min:
        if mode == GRIP:
            if rise("drift") or steer_changed:
                cand = "fresh"
        elif mode == SLIDE:
            if rise("drift"):
                cand = "cut" if sdir == -side else "resume"
            elif steer_changed:
                cand = "newcut" if sdir == -side else "resume"
        elif mode == DRIFT and steer_changed and sdir != side:
            cand = "newcut"

    if cand is not None:
        if tsl < p.t_swallow:
            ev.append(TechEvent("swallowed", t, {"attempt": cand, "since_start": tsl}))
        else:
            new_side = sdir
            if cand == "newcut":
                # the same Shift hold continues: keep shift_t and drift_gauge
                t_drift = 0.0
            else:
                shift_t = 0.0
                drift_gauge = 0.0
                t_drift = 0.0
            mode = DRIFT
            side = new_side
            beta_max = abs(beta_now())
            bonus = p.g_init * _g(v, p) * (1.0 + p.k_tg * tan)
            if cand == "newcut":
                ramp = min(1.0, max(0.0, (v - (p.v_newcut - 6.0)) / 6.0))
                bonus += p.g_newcut * ramp
            gauge, boosters = _add_gauge(gauge, boosters, bonus, p)
            drift_gauge += bonus
            tan_pre = tan
            tan = min(p.tan_max, tan + p.d_t_init)
            tan_side = side
            entry_t = p.t_entry
            tsl = 0.0
            end_spin("new_drift")
            ev.append(TechEvent("drift_start", t, {
                "kind": cand, "side": side, "speed": v, "beta": beta_now(), "tan": tan_pre,
            }))

    # 3. SLIDE: drag taps, regrip by the opposite arrow, slide end.
    if mode == SLIDE and not keys.drift:
        side_arrow = "left" if side > 0 else "right"
        opp_arrow = "right" if side > 0 else "left"
        if rise(opp_arrow):
            mode = GRIP
            regrip_cause = "opposite"
        elif rise(side_arrow):
            b_before = beta_now()
            in_range = p.beta_kkeul_lo <= abs(b_before) <= p.beta_kkeul_hi
            heading = wrap_angle(heading + side * p.tap_kick)
            v_esc = v - p.dv_esc
            if in_range:
                kkeul_t = p.t_kkeul
            ev.append(TechEvent("drag_tap", t, {
                "beta": b_before, "speed": v, "kkeul": in_range,
            }))
        elif abs(beta_now()) < p.beta_end:
            mode = GRIP
            regrip_cause = "slip"
        elif v <= v_esc:
            mode = GRIP
            regrip_cause = "escape"
        if regrip_cause is not None:
            regrip_t = p.t_regrip
            ev.append(TechEvent("regrip", t, {
                "cause": regrip_cause, "speed": v, "beta": beta_now(), "tan": tan,
            }))

    # 4. Instant boost windows, start boost, boosters, spin.
    if rise_fwd is not None:
        race_in_window = p.start_lo <= race <= p.start_hi
        if not start_used and race_in_window:
            start_used = True
            boost_t += p.start_boost_duration
            ev.append(TechEvent("start_boost", t, {"race_t": race, "key": rise_fwd}))
        elif windows:
            windows = windows[1:]
            link = ib_t > 0.0
            ib_t = min(ib_t + p.t_ib, p.t_ib_max) if link else p.t_ib
            ev.append(TechEvent("ib_fire", t, {"key": rise_fwd, "link": link}))
    if rise("boost") and boosters > 0:
        boosters -= 1
        boost_t += p.boost_duration
        ev.append(TechEvent("boost_use", t, {"boosters_left": boosters}))
    if on_pad:
        boost_t = max(boost_t, p.boost_pad_duration)

    if mode == DRIFT:
        if rise_fwd is not None:
            end_spin("forward")
        elif fall_fwd and not spin:
            spin = True
            ev.append(TechEvent("spin", t, {"speed": v}))
    else:
        end_spin("not_drift")

    # 5. Speed: throttle / brake, instant boost, boosters, drag taps.
    ib_running = ib_t > 0.0
    if ib_running and not fwd:
        ib_t = 0.0                  # no forward key held: the instant boost is cut
        ib_running = False
    boost_on = boost_t > 0.0
    b_now = beta_now()
    kk_on = kkeul_t > 0.0 and p.beta_kkeul_lo <= abs(b_now) <= p.beta_kkeul_hi
    accel = 0.0
    if keys.down and not fwd:
        accel = -p.brake
    elif fwd:
        accel = p.accel
    if fwd and ib_running:
        accel += p.a_ib
    if fwd and boost_on:
        accel += p.boost_accel
    if kk_on:
        accel += p.a_kkeul
    v = max(0.0, v + accel * dt)
    if ib_running:
        ib_t = max(0.0, ib_t - dt)

    # 6. Yaw and grip.
    yaw_ref = p.yaw_max * min(1.0, v / p.yaw_speed_ref)
    if mode == DRIFT:
        mult = p.drift_yaw_mult
        grip = p.drift_grip
        if sdir != 0 and sdir == tan_side:
            mult *= (1.0 + p.k_ty * tan)
        if entry_t > 0.0:
            mult *= p.k_entry
        if spin:
            mult *= p.spin_yaw_mult
            grip *= p.spin_grip_mult
    elif mode == SLIDE:
        mult = 1.0
        grip = p.slide_grip
    else:
        mult = 1.0
        grip = p.grip
    heading = wrap_angle(heading + sdir * yaw_ref * mult * dt)

    old_motion = motion
    if v > 1e-9:
        motion = wrap_angle(motion + wrap_angle(heading - motion) * min(1.0, grip * dt))
    else:
        motion = heading

    cap = p.beta_cap_spin if spin else p.beta_cap
    b = wrap_angle(heading - motion)
    if abs(b) > cap:
        motion = wrap_angle(heading - math.copysign(cap, b))
        b = wrap_angle(heading - motion)

    # 7. Regrip speed loss: turning the velocity toward the heading within t_regrip.
    if mode == GRIP and regrip_t > 0.0:
        dpsi = abs(wrap_angle(motion - old_motion))
        t_scale = max(0.0, 1.0 - p.t_proj_scale * min(1.0, tan))
        v = max(0.0, v - p.k_proj * v * dpsi * t_scale)

    # 8. Drift speed loss, drag, caps.
    if mode == DRIFT:
        v *= max(0.0, 1.0 - p.k_scrub * abs(math.sin(b)) * dt)
    drag_mult = p.offtrack_drag_mult if offtrack else 1.0
    v = max(0.0, v - p.drag * drag_mult * v * dt)
    vcap = p.vmax
    if ib_running:
        vcap = max(vcap, p.v_ib_cap)
    if boost_on:
        vcap = max(vcap, p.boost_vmax)
    if kk_on:
        vcap = max(vcap, p.v_kkeul_cap)
    if offtrack:
        vcap = min(vcap, p.offtrack_speed_cap)
    v = min(v, vcap)

    # 9. Position.
    x += v * math.cos(motion) * dt
    y += v * math.sin(motion) * dt

    # 10. Drift accumulators: slip max, gauge, momentum T.
    if mode == DRIFT:
        ab = abs(b)
        beta_max = max(beta_max, ab)
        shift_t += dt
        t_drift += dt
        rate = (p.r_g * _g(v, p) * math.exp(-t_drift / p.tau_g)
                * min(1.0, ab / p.beta_g) * (1.0 + p.k_tg * tan))
        gain = rate * dt
        gauge, boosters = _add_gauge(gauge, boosters, gain, p)
        drift_gauge += gain
        tan = min(p.tan_max, tan + p.r_t * min(1.0, ab / p.beta_g) * dt)
    tan *= math.exp(-dt / p.tau_t)

    new = TechState(
        x=x, y=y, heading=heading, speed=v, motion_heading=motion,
        t=t, race_t=race, start_used=start_used,
        mode=mode, drift_side=side, shift_t=shift_t, t_drift=t_drift,
        t_since_start=tsl, beta_max=beta_max, drift_gauge=drift_gauge,
        v_esc=v_esc, tan=tan, tan_side=tan_side,
        gauge=gauge, boosters=boosters, boost_t=boost_t, windows=windows,
        ib_t=ib_t, kkeul_t=kkeul_t, regrip_t=regrip_t, entry_t=entry_t, spin=spin,
        arrow_order=order, steer_dir=sdir, prev_keys=keys, spin_t=spin_t,
    )
    return new, ev


def step_control(state: TechState, action: KeyAction, params: TechParams = DEFAULT_TECH_PARAMS,
                 offtrack: bool = False, on_pad: bool = False) -> tuple[TechState, list[TechEvent]]:
    """Advance one control step (params.n_sub substeps) under a KeyAction."""
    events: list[TechEvent] = []
    for i in range(params.n_sub):
        state, ev = step_tech(state, action.frame(i), params, offtrack, on_pad)
        events.extend(ev)
    return state, events
