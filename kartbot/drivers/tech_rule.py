"""TechRuleDriver: rule-based driver for the technique physics (outputs KeyAction).

Pursuit (target point, steer, target speed) comes from PurePursuitDriver's helpers. Steering goes
out as sigma-delta arrow PWM ("pp" arrows). At each control-step boundary the scheduler picks the
next control step(s) from the observation (macros in kartbot.tech.macros):

    1. countdown start boost (forward key inside the start window, -0.10..+0.05 s around GO)
    2. a Shift hold in progress is kept for its budget (control steps), then released
    3. instant boost after a release while an instant-boost window is pending
       (link with up2 when a boost already runs; otherwise re-press up)
    4. drag taps after a full drift (only if corner drifts are enabled)
    5. follow-up drift of a chain (t_swallow respected). Straight chains alternate sides, so each
       follow-up is a counter-drift (cutting) and the yaw of the drifts cancels
    6. corner drifts by heading change d_theta over the look-ahead points, class by d_theta:
         d < d_rapid         optimised drift
         d_rapid..d_full     rapid fire (two drifts)
         d >= d_full         full drift, then drag taps
       DISABLED by default (d_drift = 99): with the guessed physics (drift yaw x0.35) corner
       drifts sent the kart off the track on the hairpin and village map at every threshold
       tried (see the report); the classes stay available for experiments
    7. new cutting on straights at speed >= v_newcut while the gauge is below 1
    8. straight chain: start of a chain of straight drifts (rule 5 continues it)
    9. booster on straights
   10. cruise (pursuit steer and throttle). In SLIDE, steering toward the drift side is held off
       (no arrow): an arrow there yaws the kart at full rate and its pulses make drag taps

Thresholds and hold lengths are design choices. The docs give d_theta thresholds 0.6 and 1.6 for
drift classes; those do not transfer to this physics. The physics they act on is a guessed model.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace

import numpy as np

from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.physics import wrap_angle
from kartbot.tech import macros as M
from kartbot.tech.keys import SigmaDelta, KeyAction, KeyDriver, KeyState
from kartbot.tech.observation import TechObservation
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import DRIFT, GRIP, SLIDE

NO_COUNTDOWN = 1e8   # race_t above this means the countdown is disabled
START_LO = -0.07     # s: fire the start boost once race time reaches this (window is -0.10..+0.05)
START_HI = 0.05


class TechRuleDriver(KeyDriver):
    name = "tech_rule"

    def __init__(self, params: TechParams = DEFAULT_TECH_PARAMS,
                 pursuit: PurePursuitDriver | None = None,
                 d_drift: float = 99.0, d_rapid: float = 0.6, d_full: float = 1.6,
                 v_drift: float = 16.0, v_chain: float = 20.0, straight_drifts: int = 3,
                 d_straight: float = 0.15, v_newcut: float = 24.0, v_boost: float = 20.0,
                 hold_opt_cs: int = 6, hold_rapid_cs: int = 4, hold_full_cs: int = 20,
                 rapid_drifts: int = 2, full_taps: int = 2, turn_end: float = 0.25,
                 lat_max: float = 0.3, heading_max: float = 0.1, chain_lat_max: float = 0.4):
        self.p = params
        self.pp = pursuit if pursuit is not None else PurePursuitDriver()
        self.d_drift = d_drift
        self.d_rapid = d_rapid
        self.d_full = d_full
        self.v_drift = v_drift
        self.v_chain = v_chain
        self.straight_drifts = straight_drifts
        self.d_straight = d_straight
        self.v_newcut = v_newcut
        self.v_boost = v_boost
        self.hold_opt_cs = hold_opt_cs
        self.hold_rapid_cs = hold_rapid_cs
        self.hold_full_cs = hold_full_cs
        self.rapid_drifts = rapid_drifts
        self.full_taps = full_taps
        self.turn_end = turn_end
        self.lat_max = lat_max
        self.heading_max = heading_max
        self.chain_lat_max = chain_lat_max
        self.decisions: Counter = Counter()
        self.last_label = ""      # label of the most recent scheduler decision (for analysis)
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self) -> None:
        self._sd = SigmaDelta()
        self._pending: list = []
        self._start_done = False
        self._chain_left = 0
        self._chain_alt = False
        self._taps_left = 0
        self._side = 1
        self._hold_kind = ""
        self._hold_turn_gated = False
        self._hold_cs = 0
        self._hold_budget = 0

    # --------------------------------------------------------------- driving
    @property
    def at_boundary(self) -> bool:
        """True when the next act_keys() call takes a new scheduler decision."""
        return not self._pending

    def act_keys(self, obs: TechObservation) -> KeyAction:
        pp = self._pursuit(obs)
        if not self._pending:
            label, macro = self._decide(obs, pp)
            self.decisions[label] += 1
            self.last_label = label
            self._pending = list(macro)
        cs = self._pending.pop(0)
        return KeyAction(frames=tuple(self._resolve(t, pp["steer"]) for t in cs))

    def _resolve(self, tpl: M.Tpl, steer: float) -> KeyState:
        if tpl.arrow == "pp":
            out = self._sd.step(steer)
        elif tpl.arrow == "left":
            out = 1
        elif tpl.arrow == "right":
            out = -1
        else:
            out = 0
        return KeyState(up=tpl.up, up2=tpl.up2, down=tpl.down, left=out > 0, right=out < 0,
                        drift=tpl.drift, boost=tpl.boost)

    # -------------------------------------------------------------- pursuit
    def _pursuit(self, obs) -> dict:
        pp = self.pp
        v = float(obs.speed)
        ahead = np.asarray(obs.centerline_ahead, dtype=float)
        lookahead = float(np.clip(pp.lookahead_speed_gain * v + pp.lookahead_base,
                                  pp.lookahead_min, pp.lookahead_max))
        tx, ty = pp._target_point(ahead, lookahead)
        alpha = math.atan2(ty, tx)
        steer = float(np.clip(pp.steer_gain * alpha / pp.steer_angle_ref, -1.0, 1.0))
        kappa = pp._curvature(ahead)
        v_target = min(pp.vmax_target, math.sqrt(pp.lat_accel / max(kappa, pp.curv_floor)))
        throttle = float(np.clip(pp.throttle_gain * (v_target - v), -1.0, 1.0))
        dth = self._heading_change(ahead)
        return {"steer": steer, "throttle": throttle, "alpha": alpha, "d": abs(dth),
                "turn": dth, "v": v}

    @staticmethod
    def _heading_change(ahead: np.ndarray) -> float:
        """Signed direction change (rad, + = left) between the 5-10 m and 25-35 m centreline
        segments in the kart frame. Its magnitude is d_theta; its sign is the turn side."""
        d_near = math.atan2(ahead[1, 1] - ahead[0, 1], ahead[1, 0] - ahead[0, 0])
        d_far = math.atan2(ahead[4, 1] - ahead[3, 1], ahead[4, 0] - ahead[3, 0])
        return wrap_angle(d_far - d_near)

    def _on_line(self, obs: TechObservation) -> bool:
        """Close to the centreline and pointing along it: straight drifts yaw and slip the kart
        sideways, so they are only started here."""
        return (abs(obs.lateral_offset) <= self.lat_max
                and abs(obs.heading_error) <= self.heading_max)

    def _cruise(self, pp: dict) -> M.Tpl:
        thr = pp["throttle"]
        return M.Tpl(up=thr > 0.05, down=thr < -0.05, arrow="pp")

    # ------------------------------------------------------------ scheduler
    def _decide(self, obs: TechObservation, pp: dict):
        cruise = self._cruise(pp)
        d = pp["d"]
        mode = obs.drift_mode

        # 1. countdown start boost
        if not self._start_done:
            if obs.race_t > NO_COUNTDOWN:
                self._start_done = True
            elif obs.race_t < START_LO:
                return "wait", M.wait(up=False)
            else:
                self._start_done = True
                if obs.race_t <= START_HI:
                    return "start_boost", [(M.Tpl(up=True, arrow="pp"),) * M.SUB]

        # 2. a Shift hold in progress: keep it while the budget lasts and the turn continues
        if mode == DRIFT:
            self._hold_cs += 1
            # keep the hold while the budget lasts and the turn is still on (at least 2 steps)
            keep = self._hold_cs < self._hold_budget
            if self._hold_turn_gated:
                keep = keep and (self._hold_cs < 2 or abs(pp["turn"]) >= self.turn_end)
            if keep:
                return "hold", [(M.Tpl(up=True, drift=True, arrow="pp"),) * M.SUB]
            return "release", M.drift_release(1)

        # 3. instant boost after a release (the window opened at drift end)
        if obs.ib_window > 0.0:
            if obs.ib_t > 0.0:
                return "link", [(M.Tpl(up=True, up2=True, arrow="none"),) * M.SUB]
            return "instant_boost", M.instant_boost_fire()

        # 4. drag taps after a full drift
        if self._taps_left > 0:
            if mode == SLIDE:
                self._taps_left -= 1
                return "drag_tap", M.drag_taps(1, self._side)
            self._taps_left = 0

        # 5. follow-up drift of a chain (must start after t_swallow from the last start).
        # Straight chains alternate sides (counter-drifts), so the yaw of each drift cancels.
        if self._chain_left > 0 and mode != DRIFT:
            if abs(obs.lateral_offset) > self.chain_lat_max:
                self._chain_left = 0            # drifting out: stop chaining, recover by cruise
            elif obs.swallow_ready:
                self._chain_left -= 1
                if self._chain_alt:
                    self._side = -self._side
                return "chain_drift", self._start_hold("rapid", self._side)
            # no arrow while waiting: PWM pulses of the drift-side arrow in SLIDE are drag taps
            return "wait", [(replace(cruise, arrow="none"),) * M.SUB]

        # 6. corner drift, class by heading change
        if mode in (GRIP, SLIDE) and d >= self.d_drift and pp["v"] >= self.v_drift:
            side = 1 if pp["turn"] > 0.0 else -1
            self._side = side
            if d < self.d_rapid:
                return "drift_opt", self._start_hold("opt", side, turn_gated=True)
            if d < self.d_full:
                self._chain_left = self.rapid_drifts - 1
                return "drift_rapid", self._start_hold("rapid", side, turn_gated=True)
            self._taps_left = self.full_taps
            return "drift_full", self._start_hold("full", side, turn_gated=True)

        # 7. new cutting on straights
        on_line = self._on_line(obs)
        if (mode == GRIP and on_line and d < self.d_straight and abs(pp["alpha"]) < 0.1
                and pp["v"] >= self.v_newcut and obs.drift_charge < 1.0
                and obs.boosters < self.p.max_boosters):
            return "newcut", M.newcut_straight(1)

        # 7b. straight chain: short drifts with alternating sides (cutting, instant boosts,
        # links and rapid fire), used on straights instead of corner drifts
        if (mode == GRIP and on_line and d < self.d_straight and pp["v"] >= self.v_chain
                and self._chain_left == 0 and self.straight_drifts >= 1):
            side = 1 if pp["alpha"] >= 0.0 else -1
            self._side = side
            self._chain_left = self.straight_drifts - 1
            self._chain_alt = True
            return "drift_straight", self._start_hold("rapid", side)

        # 8. booster on straights
        if (obs.boosters > 0 and not obs.boost_active and d < self.d_straight
                and pp["v"] >= self.v_boost and mode == GRIP):
            return "booster", [(replace(cruise, boost=True),) + (cruise,) * (M.SUB - 1)]

        # 9. cruise. In SLIDE, steering toward the drift side would yaw the kart at full rate and
        # its arrow pulses would make drag taps, so the arrow stays off; steering against the
        # drift keeps the PWM, which can regrip.
        if mode == SLIDE and pp["steer"] * obs.drift_side > 0.0:
            cruise = replace(cruise, arrow="none")
        return "cruise", [(cruise,) * M.SUB]

    def _start_hold(self, kind: str, side: int, turn_gated: bool = False) -> M.Macro:
        """Start a Shift hold of the given kind; budgets are control steps. A turn-gated hold
        also ends when the look-ahead turn falls below turn_end (corner holds)."""
        self._hold_kind = kind
        self._hold_turn_gated = turn_gated
        self._hold_cs = 1
        self._hold_budget = {"opt": self.hold_opt_cs, "rapid": self.hold_rapid_cs,
                             "full": self.hold_full_cs}[kind]
        return M.drift_hold(side, 1)
