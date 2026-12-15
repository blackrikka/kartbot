"""Shared dataclasses and the Driver interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np

N_RAYS = 9
RAY_MAX = 50.0  # metres
VECTOR_LEN = 24


@dataclass(frozen=True)
class Observation:
    rays: np.ndarray             # (N_RAYS,) float32, distance to edge / RAY_MAX in [0, 1]
    speed: float                 # m/s, >= 0
    heading_error: float         # rad, wrapped to [-pi, pi]
    lateral_offset: float        # signed offset / (width / 2); |x| > 1 means off-track
    centerline_ahead: np.ndarray  # (5, 2) metres, kart frame (x forward, y left)
    drift_charge: float          # [0, 1]
    boost_active: bool

    def to_vector(self) -> np.ndarray:
        """Fixed-order float32 vector of length 24 for the learned driver."""
        vec = np.empty(VECTOR_LEN, dtype=np.float32)
        vec[0:N_RAYS] = np.asarray(self.rays, dtype=np.float32).reshape(-1)
        vec[9] = self.speed / 30.0
        vec[10] = self.heading_error
        vec[11] = self.lateral_offset
        vec[12:22] = np.asarray(self.centerline_ahead, dtype=np.float64).reshape(-1) / 35.0
        vec[22] = self.drift_charge
        vec[23] = 1.0 if self.boost_active else 0.0
        return vec


@dataclass(frozen=True)
class Action:
    steer: float = 0.0     # [-1, 1], +1 = left
    throttle: float = 0.0  # [-1, 1], negative = brake
    drift: bool = False
    boost: bool = False

    def clipped(self) -> "Action":
        return replace(
            self,
            steer=float(min(1.0, max(-1.0, self.steer))),
            throttle=float(min(1.0, max(-1.0, self.throttle))),
        )


class Driver(ABC):
    name: str = "driver"

    def reset(self) -> None:
        """Called before each episode. Default: no state to reset."""

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        ...
