"""TechKartEnv: KartEnv with the opt-in technique physics (kartbot.tech.physics).

Input: a legacy `Action` (converted by LegacyKeyAdapter, sigma-delta steer) or a `KeyAction`
(from a KeyDriver). Output observation: TechObservation. Each step returns
info["tech_events"] (list of TechEvent for that control step), info["tech_state"] (TechState
after the step, for analysis and video) and info["adapter_input"].

Countdown: with countdown_s > 0 the episode starts at race time -countdown_s and lap time counts
from GO (race time 0). With countdown_s = 0 the countdown and the start boost are disabled and
lap time counts from reset, as in KartEnv.

Accidental techniques: a legacy driver's continuous steer is turned into arrow presses by the
adapter. Those presses can create events a driver did not intend (counter-drift starts, swallowed
starts, drag taps, instant boosts from throttle edges). For adapter input, info
["accidental_tech_events"] counts these per step, and `env.accidental_tech_count` sums them per
episode. Intended events (fresh drifts, boosts from the booster key, booster use) are not counted.

The physics values are GUESSES (see kartbot/tech/params.py); this is not the game's physics.
"""

from __future__ import annotations

import numpy as np

from kartbot.env import KartEnv
from kartbot.physics import KartParams
from kartbot.tech.keys import KeyAction, LegacyKeyAdapter
from kartbot.tech.observation import V2_TAIL_LEN, TechObservation
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import DRIFT, GRIP, NEVER, SLIDE, TechEvent, TechState, step_control
from kartbot.types import Action

_ACCIDENTAL_KINDS = frozenset({"ib_fire", "drag_tap", "swallowed", "spin", "start_boost"})


def is_accidental(ev: TechEvent) -> bool:
    """Events that an adapter-driven (legacy) driver produces by accident.

    A drift start is intended only when it is "fresh" (Shift pressed from GRIP); cut, newcut and
    resume starts come from arrow edges. Instant-boost fires, drag taps, swallowed starts, spin
    and start boosts are counted too.
    """
    if ev.kind == "drift_start":
        return ev.data.get("kind") != "fresh"
    return ev.kind in _ACCIDENTAL_KINDS


class TechKartEnv(KartEnv):
    def __init__(self, track, laps: int = 1, max_time: float | None = None, seed: int = 0,
                 terminate_offtrack: bool = True, countdown_s: float = 1.0,
                 tech_params: TechParams = DEFAULT_TECH_PARAMS):
        if countdown_s < 0.0:
            raise ValueError("countdown_s must be >= 0")
        self.tech_params = tech_params
        self.countdown_s = float(countdown_s)
        self._adapter = LegacyKeyAdapter(n_sub=tech_params.n_sub)
        self._adapter_used = False
        self._events: list[TechEvent] = []
        self._race_next = self._race_start()
        self.accidental_tech_count = 0
        super().__init__(track, params=KartParams(dt=tech_params.dt_ctrl), laps=laps,
                         max_time=max_time, seed=seed, terminate_offtrack=terminate_offtrack)

    # ------------------------------------------------------------------ public
    def reset(self, seed: int | None = None):
        self._adapter.reset()
        self._events = []
        self._adapter_used = False
        self.accidental_tech_count = 0
        self._race_next = self._race_start()
        super().reset(seed)
        self._t = -self.countdown_s          # lap time counts from GO (time 0)
        return self._observe(), self._info(off_track=abs(self._lat) > self.track.width / 2)

    # ----------------------------------------------------------------- helpers
    def _race_start(self) -> float:
        return -self.countdown_s if self.countdown_s > 0.0 else NEVER

    def _normalise_action(self, action):
        if isinstance(action, KeyAction):
            self._adapter_used = False
            return action
        if not isinstance(action, Action):
            raise TypeError(f"step() takes Action or KeyAction, got {type(action).__name__}")
        self._adapter_used = True
        return self._adapter.convert(action.clipped())

    def _physics_step(self, action: KeyAction, offtrack: bool, on_pad: bool) -> None:
        self._state, self._events = step_control(self._state, action, self.tech_params,
                                                 offtrack, on_pad)

    def _place(self, s: float, speed: float, offset: float = 0.0, dheading: float = 0.0) -> None:
        super()._place(s, speed, offset, dheading)
        self._state = TechState.from_kart(self._state, race_t=self._race_next)

    def _observe(self) -> TechObservation:
        base = super()._observe()
        st = self._state
        p = self.tech_params
        mode = st.mode
        tail = np.array([
            float(mode == GRIP), float(mode == DRIFT), float(mode == SLIDE),
            float(st.drift_side),
            st.t_drift / 1.0,
            st.beta,
            st.boosters / p.max_boosters,
            st.boost_t / p.boost_duration,
            (st.windows[0] / p.w_ib) if st.windows else 0.0,
            st.ib_t / p.t_ib,
            st.tan * st.tan_side,
            float(st.t_since_start >= p.t_swallow),
            (float(np.clip((st.v_esc - st.speed) / 5.0, -1.0, 1.0)) if mode == SLIDE else 0.0),
            (min(1.0, max(0.0, -st.race_t) / self.countdown_s)
             if self.countdown_s > 0.0 and st.race_t < 0.0 else 0.0),
        ], dtype=np.float64)
        assert tail.size == V2_TAIL_LEN
        return TechObservation(
            rays=base.rays,
            speed=base.speed,
            heading_error=base.heading_error,
            lateral_offset=base.lateral_offset,
            centerline_ahead=base.centerline_ahead,
            drift_charge=base.drift_charge,
            boost_active=base.boost_active,
            drift_mode=mode,
            drift_side=int(st.drift_side),
            t_drift=float(st.t_drift),
            beta=float(st.beta),
            boosters=int(st.boosters),
            boost_t=float(st.boost_t),
            ib_window=float(st.windows[0]) if st.windows else 0.0,
            ib_t=float(st.ib_t),
            tan=float(st.tan),
            tan_signed=float(st.tan * st.tan_side),
            swallow_ready=bool(st.t_since_start >= p.t_swallow),
            esc_margin=float(tail[12]),
            countdown_left=float(tail[13]),
            race_t=float(st.race_t),
            v2_tail=tail,
        )

    def _info(self, off_track: bool) -> dict:
        info = super()._info(off_track)
        n_acc = sum(1 for e in self._events if is_accidental(e)) if self._adapter_used else 0
        self.accidental_tech_count += n_acc
        info["tech_events"] = list(self._events)
        info["tech_state"] = self._state
        info["adapter_input"] = self._adapter_used
        info["accidental_tech_events"] = n_acc
        return info
