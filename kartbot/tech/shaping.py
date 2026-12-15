"""Outcome shaping for the option-policy ES fitness (technique physics only).

The fitness is the unchanged environment return plus RETURN_PER_S times a shaping score S, where S
is measured in "lap-second equivalents" (1 s of lap time ~ 0.52 return, see docs/REWARD_PLAN.md).
S is built from the TechEvent stream of a TechKartEnv episode:

    credits (positive)
      +1.0 per unit of gauge gained (drift_end.gauge; it already includes start and new-cut bonuses)
      +0.6 per booster use (boost_use)
      +0.3 per instant-boost fire that gains speed: dv >= 0.5 m/s within 0.2 s of the fire, or the
           fire carries the kart from below vmax to above vmax (fires at the speed cap get nothing)
      coverage 0.8 * sum_k min(1, n_k / target_k) over per-lap technique counts:
           optimised drift 3, instant boost 3, new cut 2, rapid fire 1, booster 1 (max 4 s per lap)
    penalties (-0.3 each)
      swallowed drift start; short drift whose in-hold gauge gain is below 0.02; instant-boost fire
      without gain; new cut below 18 m/s (the speed ramp of the new-cut bonus is zero there)

Positive S per lap is capped at 6 s. S is multiplied by progress_frac in shaped_fitness.
A lap-time constraint subtracts 1.0 s-equivalent per 1 % that the lap is over
(1 + lap_ref_tol) x the reference lap time (reference: the committed option policy's lap time).

All weights are DESIGN CHOICES, not game values. The physics values come from kartbot.tech.params
(GUESSES). A reward that pays for techniques can trade lap time for technique use; acceptance
(docs/REWARD_PLAN.md section 3) reports that cost.

Interpretations that the plan left open (all stated here):
  * "gauge gained" = drift_end.gauge. The new-cut bonus is inside it, so it is not added again.
    A short drift's start bonus is also inside it, so the "gauge < 0.02" test uses the in-hold
    gain (drift_end.gauge minus the start bonuses of that hold, see start_bonus()).
  * The instant-boost speed gain is measured from the speed at the start of the control step of
    the fire, and checked until 0.2 s after the fire (control-step granularity: 0.25 s at most).
    Fires with less than 0.2 s of episode left are not judged.
  * The lap penalty is applied with the same RETURN_PER_S conversion as S.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kartbot.tech.keys import KeyDriver
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import _g

RETURN_PER_S = 0.52      # return per lap-second (plan: 1 s of lap time ~ 0.52 return)


@dataclass(frozen=True)
class ShapingConfig:
    gauge_per_unit: float = 1.0
    boost_use: float = 0.6
    ib_credit: float = 0.3
    ib_gain_mps: float = 0.5          # m/s gain within ib_check_s counts as a gain
    ib_check_s: float = 0.2
    coverage_weight: float = 0.8
    # (technique, target count per lap); coverage saturates at the target
    targets: tuple = (("optimised", 3), ("instant_boost", 3), ("new_cut", 2),
                      ("rapid_fire", 1), ("booster", 1))
    penalty: float = 0.3
    short_gauge_min: float = 0.02     # in-hold gauge below this makes a short drift a penalty
    newcut_v_min: float = 18.0        # m/s; the new-cut speed ramp is zero below this
    cap_per_lap_s: float = 6.0        # cap on positive S per lap
    lap_ref_tol: float = 0.10         # lap time may be this fraction over the reference
    lap_pen_per_pct: float = 1.0      # s-equivalents per 1 % over (1 + lap_ref_tol) x reference
    return_per_s: float = RETURN_PER_S


DEFAULT_SHAPING = ShapingConfig()

POSITIVE_PARTS = ("gauge", "boost_use", "ib_gain", "coverage")
NEGATIVE_PARTS = ("pen_swallow", "pen_short", "pen_ib", "pen_newcut")


def start_bonus(params: TechParams, kind: str, speed: float, tan: float) -> float:
    """Gauge added at a drift start (same formula as kartbot.tech.physics.step_tech)."""
    bonus = params.g_init * _g(speed, params) * (1.0 + params.k_tg * tan)
    if kind == "newcut":
        ramp = min(1.0, max(0.0, (speed - (params.v_newcut - 6.0)) / 6.0))
        bonus += params.g_newcut * ramp
    return bonus


def _new_lap() -> dict:
    return {"counts": {name: 0 for name, _ in DEFAULT_SHAPING.targets},
            "parts": {k: 0.0 for k in POSITIVE_PARTS + NEGATIVE_PARTS}}


class ShapingTracker:
    """Accumulates S over one episode from the per-control-step info of TechKartEnv.

    update(info, prev_speed): info needs "tech_events" (events of this control step),
    "tech_state" (TechState after the step) and "lap" (completed laps); prev_speed is the speed at
    the start of the step (the reference for instant-boost gains). Events are charged to the lap
    that is running when they happen.
    """

    def __init__(self, params: TechParams = DEFAULT_TECH_PARAMS,
                 cfg: ShapingConfig = DEFAULT_SHAPING):
        self.p = params
        self.cfg = cfg
        self._laps: list[dict] = [_new_lap()]
        self._lap_idx = 0
        self._hold_bonus = 0.0           # start bonuses of the open Shift hold
        self._last_end_t: float | None = None
        self._last_end_window = False
        self._pending_ib: list[dict] = []  # fires waiting for their speed check
        self.ib_fires = 0
        self.ib_gains = 0

    # ------------------------------------------------------------------ input
    def update(self, info: dict, prev_speed: float) -> None:
        st = info["tech_state"]
        now = float(st.t)
        lap = self._laps[self._lap_idx]
        self._check_pending(now, float(st.speed))
        for ev in info["tech_events"]:
            self._event(ev, lap, float(prev_speed))
        target_lap = int(info.get("lap", self._lap_idx))
        while self._lap_idx < target_lap:
            self._lap_idx += 1
            self._laps.append(_new_lap())

    def _event(self, ev, lap: dict, prev_speed: float) -> None:
        cfg = self.cfg
        k = ev.kind
        d = ev.data
        if k == "drift_start":
            kind = d.get("kind")
            speed = float(d["speed"])
            if kind != "newcut":
                self._hold_bonus = 0.0           # a new Shift hold; a newcut continues the hold
            self._hold_bonus += start_bonus(self.p, kind, speed, float(d.get("tan", 0.0)))
            if kind == "newcut":
                if speed < cfg.newcut_v_min:
                    lap["parts"]["pen_newcut"] -= cfg.penalty
                else:
                    lap["counts"]["new_cut"] += 1
            if (kind != "newcut" and self._last_end_t is not None
                    and 0.0 <= ev.t - self._last_end_t <= self.p.w_ib and self._last_end_window):
                lap["counts"]["rapid_fire"] += 1
                self._last_end_window = False
        elif k == "drift_end":
            gauge = float(d["gauge"])
            lap["parts"]["gauge"] += cfg.gauge_per_unit * gauge
            in_hold = gauge - self._hold_bonus
            self._hold_bonus = 0.0
            cls = d["cls"]
            if cls == "short" and in_hold < cfg.short_gauge_min:
                lap["parts"]["pen_short"] -= cfg.penalty
            if cls == "optimised":
                lap["counts"]["optimised"] += 1
            window = cls != "short" and float(d["beta_max"]) >= self.p.beta_ib
            self._last_end_t = float(ev.t)
            self._last_end_window = window
        elif k == "ib_fire":
            lap["counts"]["instant_boost"] += 1
            self.ib_fires += 1
            self._pending_ib.append({"t": float(ev.t), "v_ref": prev_speed, "crossed": False})
        elif k == "boost_use":
            lap["parts"]["boost_use"] += cfg.boost_use
            lap["counts"]["booster"] += 1
        elif k == "swallowed":
            lap["parts"]["pen_swallow"] -= cfg.penalty

    def _check_pending(self, now: float, speed: float) -> None:
        cfg = self.cfg
        vmax = self.p.vmax
        keep = []
        for pend in self._pending_ib:
            if speed - pend["v_ref"] >= cfg.ib_gain_mps or (
                    pend["v_ref"] < vmax and speed > vmax):
                self._credit_ib(pend)
            elif now - pend["t"] >= cfg.ib_check_s - 1e-9:
                self._laps[self._lap_idx]["parts"]["pen_ib"] -= cfg.penalty
            else:
                keep.append(pend)
        self._pending_ib = keep

    def _credit_ib(self, pend: dict) -> None:
        self._laps[self._lap_idx]["parts"]["ib_gain"] += self.cfg.ib_credit
        self.ib_gains += 1

    # ----------------------------------------------------------------- output
    def summary(self) -> dict:
        """S per lap and in total. Positive parts are capped per lap; penalties are not."""
        cfg = self.cfg
        per_lap = []
        for lap in self._laps:
            parts = dict(lap["parts"])
            cov = 0.0
            for name, target in cfg.targets:
                cov += min(1.0, lap["counts"][name] / float(target))
            parts["coverage"] = cfg.coverage_weight * cov
            pos_raw = sum(parts[k] for k in POSITIVE_PARTS)
            neg = sum(parts[k] for k in NEGATIVE_PARTS)
            pos = min(pos_raw, cfg.cap_per_lap_s)
            per_lap.append({"S": pos + neg, "pos_raw": pos_raw, "pos": pos, "neg": neg,
                            "parts": parts, "counts": dict(lap["counts"])})
        total_parts = {k: sum(lap["parts"][k] for lap in per_lap) for k in per_lap[0]["parts"]}
        return {"S": sum(lap["S"] for lap in per_lap), "per_lap": per_lap,
                "parts": total_parts, "ib_fires": self.ib_fires, "ib_gains": self.ib_gains}


def rollout_shaped(env, driver, seed: int = 0, cfg: ShapingConfig = DEFAULT_SHAPING) -> dict:
    """run_episode with the shaping tracker alongside. Same env calls and actions as
    kartbot.env.run_episode, so "return" is identical to run_episode's return for the same seed.
    """
    obs, info = env.reset(seed=seed)
    driver.reset()
    tracker = ShapingTracker(env.tech_params, cfg)
    total = 0.0
    terminated = truncated = False
    key_driver = isinstance(driver, KeyDriver)
    while not (terminated or truncated):
        prev_speed = float(obs.speed)
        action = driver.act_keys(obs) if key_driver else driver.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        tracker.update(info, prev_speed)
    finished = bool(info["finished"])
    total_len = env.laps * env.track.length
    summary = tracker.summary()
    return {
        "finished": finished,
        "lap_time": float(info["t"]) if finished else None,
        "progress_frac": float(min(1.0, max(0.0, info["progress_m"] / total_len))),
        "return": float(total),
        "S": float(summary["S"]),
        "summary": summary,
    }


def lap_constraint(lap_time: float | None, ref_lap: float | None,
                   cfg: ShapingConfig = DEFAULT_SHAPING) -> float:
    """s-equivalents subtracted for a lap more than lap_ref_tol over the reference."""
    if lap_time is None or ref_lap is None or ref_lap <= 0.0:
        return 0.0
    if lap_time <= ref_lap * (1.0 + cfg.lap_ref_tol):
        return 0.0
    over_pct = (lap_time / ref_lap - 1.0 - cfg.lap_ref_tol) * 100.0
    return cfg.lap_pen_per_pct * over_pct


def shaped_fitness(r: dict, s: float, cfg: ShapingConfig = DEFAULT_SHAPING,
                   ref_lap: float | None = None, km: float | None = None) -> float:
    """Shaped return of one rollout: return + RETURN_PER_S * (progress_frac * S - lap penalty).

    r is a rollout_shaped() result (needs return, finished, lap_time, progress_frac); s is its S.
    Divided by km when given (per-km normalisation, as the plain return).
    """
    penalty = lap_constraint(r["lap_time"] if r["finished"] else None, ref_lap, cfg)
    val = r["return"] + cfg.return_per_s * (r["progress_frac"] * s - penalty)
    return val / km if km else val
