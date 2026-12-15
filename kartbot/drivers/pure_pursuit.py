"""Rule-based pure-pursuit driver using only the observation's centreline_ahead.

Gains (the PLAN.md values; NOT tuned: all 5 tracks finish at seed 0 with these, lap times
18.7-30.1 s against limits of 77-128 s):
    lookahead_base=5.0, lookahead_speed_gain=0.5, lookahead_min=6.0, lookahead_max=30.0
    steer_gain=2.0, steer_angle_ref=0.6 rad
    vmax_target=30.0, lat_accel=16.0 (m/s^2 cornering limit), curv_floor=1e-3
    throttle_gain=0.3
    drift_alpha=0.35 rad, drift_speed=15.0 m/s
    boost_steer_max=0.3
Target speed uses Menger curvature of the three farthest look-ahead points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kartbot.types import Action, Driver, Observation

# arc distances of centerline_ahead points (must match kartbot.env.AHEAD_DISTS)
_AHEAD_DISTS = np.array([5.0, 10.0, 15.0, 25.0, 35.0])


@dataclass
class PurePursuitDriver(Driver):
    name: str = "pure_pursuit"
    lookahead_base: float = 5.0
    lookahead_speed_gain: float = 0.5
    lookahead_min: float = 6.0
    lookahead_max: float = 30.0
    steer_gain: float = 2.0
    steer_angle_ref: float = 0.6
    vmax_target: float = 30.0
    lat_accel: float = 16.0
    curv_floor: float = 1e-3
    throttle_gain: float = 0.3
    drift_alpha: float = 0.35
    drift_speed: float = 15.0
    boost_steer_max: float = 0.3

    def reset(self) -> None:
        """Stateless driver: nothing to reset."""

    def _target_point(self, ahead: np.ndarray, lookahead: float) -> np.ndarray:
        x = float(np.interp(lookahead, _AHEAD_DISTS, ahead[:, 0]))
        y = float(np.interp(lookahead, _AHEAD_DISTS, ahead[:, 1]))
        return np.array([x, y])

    def _curvature(self, ahead: np.ndarray) -> float:
        """Menger curvature through the three farthest look-ahead points."""
        p1, p2, p3 = ahead[2], ahead[3], ahead[4]
        a = float(np.hypot(*(p2 - p1)))
        b = float(np.hypot(*(p3 - p2)))
        c = float(np.hypot(*(p3 - p1)))
        cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
        denom = a * b * c
        if denom < 1e-9:
            return 0.0
        return 2.0 * abs(cross) / denom

    def act(self, obs: Observation) -> Action:
        v = float(obs.speed)
        ahead = np.asarray(obs.centerline_ahead, dtype=float)

        lookahead = float(np.clip(self.lookahead_speed_gain * v + self.lookahead_base,
                                  self.lookahead_min, self.lookahead_max))
        tx, ty = self._target_point(ahead, lookahead)
        alpha = math.atan2(ty, tx)
        steer = float(np.clip(self.steer_gain * alpha / self.steer_angle_ref, -1.0, 1.0))

        kappa = self._curvature(ahead)
        v_target = min(self.vmax_target, math.sqrt(self.lat_accel / max(kappa, self.curv_floor)))
        throttle = float(np.clip(self.throttle_gain * (v_target - v), -1.0, 1.0))

        drift = abs(alpha) > self.drift_alpha and v > self.drift_speed
        boost = obs.drift_charge >= 1.0 and abs(steer) < self.boost_steer_max
        return Action(steer=steer, throttle=throttle, drift=drift, boost=boost)
