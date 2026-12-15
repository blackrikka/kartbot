"""Observation for the technique physics.

`to_vector()` (inherited) is the legacy 24-long vector, so legacy learned policies still run on
TechKartEnv. `to_vector_v2()` appends 14 technique features for a 38-long vector. In the tech env
the legacy `drift_charge` slot carries the gauge, so the gauge is not repeated in the v2 block.

v2 block, in order (all values computed by TechKartEnv with its TechParams):
    drift mode one-hot (GRIP, DRIFT, SLIDE)          3
    drift side (+1 left, -1 right, 0 none)            1
    t_drift / 1 s                                      1
    beta (rad, signed slip)                            1
    boosters / max_boosters                            1
    boost_t / boost_duration                           1
    oldest pending instant-boost window / W_ib         1
    running instant boost time / T_ib                  1
    signed momentum T (T times tan side)               1
    swallow-ready flag (t_since_start >= t_swallow)    1
    clip((v_esc - v) / 5), SLIDE only, else 0          1
    countdown left, fraction of countdown_s            1
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kartbot.types import Observation

LEGACY_LEN = 24
V2_TAIL_LEN = 14
V2_LEN = LEGACY_LEN + V2_TAIL_LEN  # 38


@dataclass(frozen=True)
class TechObservation(Observation):
    drift_mode: str = "GRIP"
    drift_side: int = 0
    t_drift: float = 0.0          # s
    beta: float = 0.0             # rad, signed slip
    boosters: int = 0
    boost_t: float = 0.0          # s remaining of booster / start boost
    ib_window: float = 0.0        # s remaining of the oldest pending instant-boost window
    ib_t: float = 0.0             # s remaining of a running instant boost
    tan: float = 0.0              # momentum T, unsigned
    tan_signed: float = 0.0       # momentum T times its side
    swallow_ready: bool = True
    esc_margin: float = 0.0       # clip((v_esc - v) / 5), SLIDE only
    countdown_left: float = 0.0   # fraction of countdown_s still to run, 0 after GO
    race_t: float = 1e9          # s since GO (negative during countdown)
    v2_tail: np.ndarray = field(default_factory=lambda: np.zeros(V2_TAIL_LEN))

    def to_vector_v2(self) -> np.ndarray:
        """float32 vector of length 38: legacy 24 followed by the 14 technique features."""
        tail = np.asarray(self.v2_tail, dtype=np.float32).reshape(-1)
        if tail.size != V2_TAIL_LEN:
            raise ValueError(f"v2_tail must have {V2_TAIL_LEN} entries, got {tail.size}")
        return np.concatenate([self.to_vector(), tail]).astype(np.float32)
