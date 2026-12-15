"""Outcome shaping (kartbot.tech.shaping): scripted key scenarios, tracker unit tests and the
fitness helpers. Values are GUESS-based (kartbot/tech/params.py); tests check signs, margins and
the bookkeeping, not the game's numbers."""

from __future__ import annotations

import math

import pytest

from kartbot.env import run_episode
from kartbot.drivers.tech_rule import TechRuleDriver
from kartbot.tech.env import TechKartEnv
from kartbot.tech.keys import KeyAction, KeyState as K
from kartbot.tech.params import DEFAULT_TECH_PARAMS as P
from kartbot.tech.physics import TechEvent, TechState, step_control, step_tech
from kartbot.tech.shaping import (DEFAULT_SHAPING, RETURN_PER_S, ShapingTracker,
                                  lap_constraint, rollout_shaped, shaped_fitness, start_bonus)

CS = 0.05  # control step, s


def script(segs, speed: float = 24.0, cfg=DEFAULT_SHAPING):
    """Run (seconds, KeyState) segments through step_control, one control step at a time, feeding
    the tracker exactly as rollout_shaped does. Durations must be whole control steps."""
    tracker = ShapingTracker(P, cfg)
    st = TechState(speed=speed)
    events = []
    for sec, keys in segs:
        n = round(sec / CS)
        assert abs(n * CS - sec) < 1e-9, "segments must be whole control steps"
        for _ in range(n):
            prev = st.speed
            st, ev = step_control(st, KeyAction(frames=(keys,) * P.n_sub), P)
            events.extend(ev)
            tracker.update({"tech_events": ev, "tech_state": st, "lap": 0}, prev)
    return st, events, tracker.summary()


def parts(summary) -> dict:
    return summary["parts"]


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


# ------------------------------------------------------ scripted physics scenarios

def test_optimised_drift_then_instant_boost_earns_gauge_and_ib_credit():
    segs = [(0.25, K(up=True, drift=True, left=True)),   # optimised drift
            (0.10, K(up=True)),                          # release Shift, keep up
            (0.05, K()),                                 # cut the forward key
            (0.50, K(up=True))]                          # re-press up: instant boost
    _, ev, s = script(segs)
    assert [e.data["cls"] for e in kinds(ev, "drift_end")] == ["optimised"]
    assert len(kinds(ev, "ib_fire")) == 1
    p = parts(s)
    assert p["gauge"] > 0.0
    assert p["ib_gain"] == pytest.approx(DEFAULT_SHAPING.ib_credit)
    assert p["pen_ib"] == 0.0
    assert s["S"] > 0.0


def test_short_drift_of_0p1_s_takes_the_penalty_at_speed_and_at_low_speed():
    segs = [(0.10, K(up=True, drift=True, left=True)), (0.50, K(up=True))]
    for speed in (24.0, 14.0):
        _, ev, s = script(segs, speed=speed)
        assert [e.data["cls"] for e in kinds(ev, "drift_end")] == ["short"]
        assert parts(s)["pen_short"] == pytest.approx(-DEFAULT_SHAPING.penalty)
        assert parts(s)["ib_gain"] == 0.0
        # no coverage here: S is the gauge credit minus the short-drift penalty
        assert s["S"] == pytest.approx(parts(s)["gauge"] - DEFAULT_SHAPING.penalty)


def test_swallowed_counter_drift_is_penalised():
    segs = [(0.05, K(up=True, drift=True, left=True)),   # drift start (fresh)
            (0.05, K(up=True)),                          # release Shift
            (0.10, K(up=True, drift=True, right=True)),  # counter-drift 0.15 s after start
            (0.50, K(up=True))]
    _, ev, s = script(segs)
    assert len(kinds(ev, "swallowed")) == 1
    assert parts(s)["pen_swallow"] == pytest.approx(-DEFAULT_SHAPING.penalty)


def test_counter_drift_after_t_swallow_is_not_penalised_as_swallowed():
    segs = [(0.05, K(up=True, drift=True, left=True)),
            (0.25, K(up=True)),
            (0.25, K(up=True, drift=True, right=True)),  # 0.30 s after the start
            (0.30, K(up=True))]
    _, ev, s = script(segs)
    assert kinds(ev, "swallowed") == []
    assert parts(s)["pen_swallow"] == 0.0


def test_start_bonus_matches_the_physics_gauge_at_drift_start():
    # one substep: the drift starts and accumulates (almost) nothing in-hold yet
    st, ev = step_tech(TechState(speed=24.0), K(up=True, drift=True, left=True), P)
    start = kinds(ev, "drift_start")[0]
    assert start.data["kind"] == "fresh"
    assert st.drift_gauge == pytest.approx(
        start_bonus(P, "fresh", start.data["speed"], start.data["tan"]), abs=1e-3)
    assert start_bonus(P, "fresh", 24.0, 0.0) == pytest.approx(
        P.g_init * min(1.0, (24.0 - P.g_v_lo) / (P.g_v_hi - P.g_v_lo)))


# ---------------------------------------------------- tracker unit tests (synthetic events)

def _feed(tracker, events, t, speed, prev, lap=0):
    st = TechState(t=t, speed=speed)
    tracker.update({"tech_events": events, "tech_state": st, "lap": lap}, prev)


def test_fire_at_the_speed_cap_gets_no_credit():
    tr = ShapingTracker()
    fire = TechEvent("ib_fire", 1.0, {"key": "up", "link": False})
    _feed(tr, [fire], t=1.0, speed=34.0, prev=34.0)          # fired with v_ref = 34 (> vmax)
    for k in range(1, 6):                                     # speed stays at the cap
        _feed(tr, [], t=1.0 + 0.05 * k, speed=34.0, prev=34.0)
    s = tr.summary()
    assert parts(s)["ib_gain"] == 0.0
    assert parts(s)["pen_ib"] == pytest.approx(-DEFAULT_SHAPING.penalty)


def test_fire_that_takes_the_kart_from_below_vmax_to_above_gets_credit():
    tr = ShapingTracker()
    fire = TechEvent("ib_fire", 1.0, {"key": "up", "link": False})
    _feed(tr, [fire], t=1.0, speed=29.8, prev=29.8)
    _feed(tr, [], t=1.05, speed=30.6, prev=29.8)              # above vmax, started below
    assert parts(tr.summary())["ib_gain"] == pytest.approx(DEFAULT_SHAPING.ib_credit)


def test_new_cut_below_18_m_s_is_penalised_and_not_counted():
    tr = ShapingTracker()
    _feed(tr, [TechEvent("drift_start", 1.0, {"kind": "newcut", "speed": 15.0, "tan": 0.0})],
          t=1.0, speed=15.0, prev=15.0)
    s = tr.summary()
    assert parts(s)["pen_newcut"] == pytest.approx(-DEFAULT_SHAPING.penalty)
    assert s["per_lap"][0]["counts"]["new_cut"] == 0


def test_new_cut_at_speed_is_counted_and_not_penalised():
    tr = ShapingTracker()
    _feed(tr, [TechEvent("drift_start", 1.0, {"kind": "newcut", "speed": 24.5, "tan": 0.0})],
          t=1.0, speed=24.5, prev=24.5)
    s = tr.summary()
    assert parts(s)["pen_newcut"] == 0.0
    assert s["per_lap"][0]["counts"]["new_cut"] == 1


def test_positive_s_is_capped_per_lap_but_penalties_are_not():
    tr = ShapingTracker()
    boosts = [TechEvent("boost_use", 0.1 * i, {"boosters_left": 0}) for i in range(30)]
    swallows = [TechEvent("swallowed", 5.0 + i, {"attempt": "fresh", "since_start": 0.1})
                for i in range(2)]
    _feed(tr, boosts + swallows, t=6.0, speed=24.0, prev=24.0)
    lap = tr.summary()["per_lap"][0]
    assert lap["pos_raw"] > DEFAULT_SHAPING.cap_per_lap_s
    assert lap["pos"] == pytest.approx(DEFAULT_SHAPING.cap_per_lap_s)
    assert lap["neg"] == pytest.approx(-2 * DEFAULT_SHAPING.penalty)
    assert lap["S"] == pytest.approx(DEFAULT_SHAPING.cap_per_lap_s - 2 * DEFAULT_SHAPING.penalty)


def test_coverage_saturates_at_the_target():
    tr = ShapingTracker()
    fires = [TechEvent("ib_fire", 0.1 * i, {"key": "up", "link": False}) for i in range(10)]
    _feed(tr, fires, t=2.0, speed=24.0, prev=24.0)
    # 10 instant boosts against a target of 3: the instant-boost term is at its maximum (1)
    # and the optimised, new-cut, rapid-fire and booster terms are 0, so coverage = 0.8 * 1
    assert tr.summary()["per_lap"][0]["parts"]["coverage"] == pytest.approx(
        DEFAULT_SHAPING.coverage_weight * 1.0)


def test_drift_end_gauge_is_credited_in_full():
    tr = ShapingTracker()
    _feed(tr, [TechEvent("drift_end", 1.0, {"cls": "full", "duration": 1.0, "beta_max": 0.4,
                                            "gauge": 0.5})], t=1.0, speed=24.0, prev=24.0)
    assert parts(tr.summary())["gauge"] == pytest.approx(0.5)


# ------------------------------------------------------------- rollouts and fitness

def test_rollout_return_equals_run_episode_return_on_a_track():
    a = run_episode(TechKartEnv("oval", seed=0, countdown_s=1.0), TechRuleDriver(), seed=0)
    b = rollout_shaped(TechKartEnv("oval", seed=0, countdown_s=1.0), TechRuleDriver(), seed=0)
    assert b["return"] == a["return"]
    assert b["finished"] == a["finished"]
    assert b["lap_time"] == a["lap_time"]


def test_rollout_shaped_is_deterministic():
    r1 = rollout_shaped(TechKartEnv("oval", seed=1, countdown_s=1.0), TechRuleDriver(), seed=1)
    r2 = rollout_shaped(TechKartEnv("oval", seed=1, countdown_s=1.0), TechRuleDriver(), seed=1)
    assert r1["S"] == r2["S"]
    assert r1["return"] == r2["return"]
    assert r1["summary"]["parts"] == r2["summary"]["parts"]


def test_lap_constraint_free_up_to_tolerance_then_one_s_per_percent():
    cfg = DEFAULT_SHAPING
    assert lap_constraint(11.0, 10.0, cfg) == 0.0           # 10 % over: free
    assert lap_constraint(10.5, 10.0, cfg) == 0.0
    assert lap_constraint(12.0, 10.0, cfg) == pytest.approx(10.0)  # 20 % over -> 10 % excess
    assert lap_constraint(None, 10.0, cfg) == 0.0
    assert lap_constraint(12.0, None, cfg) == 0.0


def test_shaped_fitness_scales_s_by_progress_and_subtracts_the_lap_penalty():
    cfg = DEFAULT_SHAPING
    r = {"return": 100.0, "finished": True, "lap_time": 12.0, "progress_frac": 1.0}
    assert shaped_fitness(r, 0.0, cfg, ref_lap=10.0) == pytest.approx(
        100.0 - RETURN_PER_S * 10.0)
    r2 = dict(r, finished=False, lap_time=None, progress_frac=0.5)
    assert shaped_fitness(r2, 4.0, cfg, ref_lap=10.0) == pytest.approx(100.0 + RETURN_PER_S * 2.0)
    assert shaped_fitness(r, 0.0, cfg, ref_lap=10.0, km=2.0) == pytest.approx(
        (100.0 - RETURN_PER_S * 10.0) / 2.0)
