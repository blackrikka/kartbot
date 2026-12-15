"""Kart dynamics. SI units, explicit Euler, deterministic."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kartbot.types import Action

BOOST_CHARGE_COST = 1.0


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class KartParams:
    vmax: float = 30.0
    accel: float = 10.0
    brake: float = 25.0
    drag: float = 0.04              # deceleration = drag * v (1/s)
    yaw_max: float = 2.2            # rad/s
    yaw_speed_ref: float = 6.0      # steering scaled by min(1, v / ref)
    grip: float = 10.0             # 1/s, velocity direction lerp rate
    drift_v_min: float = 12.0
    drift_grip: float = 2.5
    drift_yaw_mult: float = 1.5
    drift_speed_loss: float = 0.04  # fraction per second
    drift_charge_rate: float = 0.7  # per second
    drift_charge_max: float = 1.0
    boost_duration: float = 1.5     # s, from using a full charge
    boost_pad_duration: float = 1.0  # s, minimum boost from a pad
    boost_accel: float = 15.0       # added to accel while throttle > 0 and boosting
    boost_vmax: float = 40.0
    offtrack_speed_cap: float = 10.0
    offtrack_drag_mult: float = 4.0
    dt: float = 0.05                # s (20 Hz)


DEFAULT_PARAMS = KartParams()


@dataclass(frozen=True)
class KartState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0          # direction the kart faces, rad
    speed: float = 0.0            # m/s, >= 0
    motion_heading: float = 0.0   # direction of velocity, rad (lerps toward heading)
    boost_timer: float = 0.0      # s remaining
    drift_charge: float = 0.0     # [0, drift_charge_max]

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


def step_kart(state: KartState, action: Action, params: KartParams = DEFAULT_PARAMS,
              offtrack: bool = False, on_boost_pad: bool = False) -> KartState:
    """Advance the kart by params.dt.

    Order: throttle/brake -> yaw -> grip lerp -> drag/caps -> position.
    """
    p = params
    dt = p.dt
    v = state.speed
    charge = state.drift_charge
    boost_t = state.boost_timer

    drifting = bool(action.drift) and v > p.drift_v_min
    if drifting:
        charge = min(p.drift_charge_max, charge + p.drift_charge_rate * dt)
    if action.boost and charge >= BOOST_CHARGE_COST:
        boost_t = max(boost_t, p.boost_duration)
        charge = 0.0
    if on_boost_pad:
        boost_t = max(boost_t, p.boost_pad_duration)
    boosting = boost_t > 0.0

    # throttle / brake
    thr = action.throttle
    if thr >= 0.0:
        accel = thr * (p.accel + (p.boost_accel if boosting else 0.0))
    else:
        accel = thr * p.brake
    v = max(0.0, v + accel * dt)

    # yaw
    yaw_rate = action.steer * p.yaw_max * min(1.0, v / p.yaw_speed_ref)
    grip = p.grip
    if drifting:
        yaw_rate *= p.drift_yaw_mult
        grip = p.drift_grip
    heading = wrap_angle(state.heading + yaw_rate * dt)

    # grip: velocity direction lerps toward heading
    if v > 1e-9:
        psi = wrap_angle(state.motion_heading
                         + wrap_angle(heading - state.motion_heading) * min(1.0, grip * dt))
    else:
        psi = heading

    # drag, drift speed loss, speed caps
    if drifting:
        v *= (1.0 - p.drift_speed_loss * dt)
    drag_mult = p.offtrack_drag_mult if offtrack else 1.0
    v = max(0.0, v - p.drag * drag_mult * v * dt)
    vcap = p.boost_vmax if boosting else p.vmax
    if offtrack:
        vcap = min(vcap, p.offtrack_speed_cap)
    v = min(v, vcap)

    # position
    x = state.x + v * math.cos(psi) * dt
    y = state.y + v * math.sin(psi) * dt

    return KartState(
        x=x,
        y=y,
        heading=heading,
        speed=v,
        motion_heading=psi,
        boost_timer=max(0.0, boost_t - dt),
        drift_charge=charge,
    )
